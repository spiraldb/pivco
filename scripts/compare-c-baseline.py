#!/usr/bin/env python3
"""Compare immutable local Rust snapshots with the pinned C reference on CPU4.

The v4 tier retains host extensions. minimum-v4 caps Rust to F/BW/DQ/VL
and selects C's AVX2 backend, because its AVX-512 backend requires VBMI2.
C has no alphabetic OP mode: compare the four shared Huffman modes.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "target/x86-prs"
TOOL = Path(subprocess.check_output(
    ["rustup", "which", "--toolchain", "1.100.0", "cargo"], text=True
).strip()).parent
C_COMMIT = "16b48fcfcbd5cd71d945eb48e2702eec398bb36b"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def geomean(values):
    return math.exp(statistics.mean(map(math.log, values)))


def summarize(path):
    rows = list(csv.DictReader(path.open(), delimiter="\t"))
    assert len(rows) == 4 * len([f for f in (ROOT / ".bench-data/bytes").iterdir() if f.is_file() and f.suffix != ".tmp"])
    for r in rows:
        for k in ["bytes", "ours_size", "c_size"]:
            r[k] = int(r[k])
        for op in ["encode", "decode"]:
            r[op + "_speedup"] = float(r["c_" + op + "_ns"]) / float(r["ours_" + op + "_ns"])
        r["encoded_size_ratio"] = r["ours_size"] / r["c_size"]
    groups = {}
    subsets = [("all", rows), ("integer_columns", [r for r in rows if r["input"].endswith(".u8")]),
               ("text_and_binary", [r for r in rows if not r["input"].endswith(".u8")])]
    subsets += [(m, [r for r in rows if r["mode"] == m]) for m in ["ph", "pha", "pha-auto", "pha-exact"]]
    for name, subset in subsets:
        groups[name] = {"cases": len(subset),
            **{op + "_speedup": geomean([r[op + "_speedup"] for r in subset]) for op in ["encode", "decode"]},
            "encoded_size_ratio": geomean([r["encoded_size_ratio"] for r in subset]),
            "max_encoded_size_growth_pct": max(100 * (r["encoded_size_ratio"] - 1) for r in subset),
            "equal_or_smaller_encoded_cases": sum(r["ours_size"] <= r["c_size"] for r in subset),
            "both_operations_ge2x_and_equal_or_smaller_encoded": sum(r["encode_speedup"] >= 2 and r["decode_speedup"] >= 2 and r["ours_size"] <= r["c_size"] for r in subset)}
    return {"groups": groups, "rows": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--versions", nargs="+", default=["candidate-current-final-v35"])
    p.add_argument("--tiers", nargs="+", choices=["v3", "v4", "minimum-v4"], default=["v3", "v4"])
    p.add_argument("--result", required=True, help="Fresh filename stem; existing measurements are never replaced")
    p.add_argument("--max-bytes", type=int, default=512 << 10, help="Zero means whole files")
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--ms", type=int, default=25)
    p.add_argument("--cc", default="/usr/bin/gcc14-gcc")
    p.add_argument("--cxx", default="/usr/bin/gcc14-c++")
    args = p.parse_args()
    if Path(args.result).name != args.result or args.samples < 1 or args.ms < 1 or args.max_bytes < 0:
        p.error("Use a plain result stem and positive sample/time settings")
    versions = json.loads((OUT / "versions.json").read_text())
    if set(args.versions) - versions.keys():
        p.error("Unknown snapshot label")
    if not Path(args.cc).is_file() or not Path(args.cxx).is_file():
        p.error("C compiler missing; specify --cc and --cxx")
    c_source = ROOT / ".bench-data/pivco-huffman"
    head = subprocess.check_output(["git", "-C", str(c_source), "rev-parse", "HEAD"], text=True).strip()
    assert head == C_COMMIT, "C baseline commit differs from the repository pin"
    assert not subprocess.check_output(["git", "-C", str(c_source), "status", "--porcelain", "--untracked-files=no"], text=True), "C baseline has tracked edits"
    runner = ROOT / "pivco-bench/examples/vs_c_paired.rs"
    metadata = {"c_commit": head, "cc_version": subprocess.check_output([args.cc, "--version"], text=True),
                "runner_sha256": digest(runner), "max_bytes": args.max_bytes,
                "samples": args.samples, "batch_ms": args.ms, "runs": {},
                "scope": "Four shared Huffman modes; OP has no C equivalent. Same-process paired batches, alternating first side, CPU4, same input and block size. Rust no_std unless snapshot explicitly enables std; C Release/O3 with per-kernel ISA flags. Encoded sizes include each implementation's container."}
    destination = OUT / (args.result + ".json")
    assert not destination.exists(), "Use a fresh --result"
    for label in args.versions:
        src = OUT / "sources" / label
        h = hashlib.sha256()
        for f in sorted(src.glob("src/**/*.rs")):
            h.update(str(f.relative_to(src)).encode()); h.update(f.read_bytes())
        assert h.hexdigest() == versions[label]["source_sha256"], label
        shutil.copyfile(runner, src / "pivco-bench/examples/vs_c_paired.rs")
        for tier in args.tiers:
            stem = OUT / f"{args.result}-{label}-{tier}"
            tsv, raw, log = [Path(str(stem) + suffix) for suffix in [".tsv", "-raw.tsv", "-build.log"]]
            assert not tsv.exists() and not raw.exists(), "Use a fresh --result"
            target = OUT / "c-comparison-build" / label / tier
            flags = f"-C target-cpu=x86-64-{'v3' if tier == 'v3' else 'v4'} -C force-frame-pointers=yes"
            if tier == "minimum-v4":
                flags += ' --cfg=pivco_kernel_cap="x86-64-v4"'
            env = os.environ | {"RUSTC": str(TOOL / "rustc"), "RUSTDOC": str(TOOL / "rustdoc"),
                "RUSTUP_TOOLCHAIN": "1.100.0", "CARGO_PROFILE_RELEASE_DEBUG": "1", "CC": args.cc, "CXX": args.cxx,
                "RUSTFLAGS": flags, "CARGO_TARGET_DIR": str(target), "PIVCO_BENCH_DATA": str(ROOT / ".bench-data"), "PIVCO_BENCH_REQUIRE_C": "1"}
            build = [str(TOOL / "cargo"), "build", "--release", "--offline", "--manifest-path", str(src / "Cargo.toml"), "-p", "pivco-bench", "--example", "vs_c_paired"]
            if versions[label].get("features"):
                build += ["--features", ",".join("pivco/" + f for f in versions[label]["features"])]
            with log.open("w") as f:
                subprocess.run(build, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
            cache = list(target.glob("**/CMakeCache.txt"))
            assert len(cache) == 1
            assert "PIVCO_PROF:BOOL=OFF" in cache[0].read_text(), "C profiling must be disabled"
            selected_cc = next(l.split("=", 1)[1] for l in cache[0].read_text().splitlines() if l.startswith("CMAKE_C_COMPILER:"))
            assert Path(selected_cc).resolve() == Path(args.cc).resolve(), (selected_cc, args.cc)
            prims = "avx512_spr_gnr" if tier == "v4" else "x86_avx2_intel"
            env |= {"PIVCO_PRIMS": prims, "PIVCO_BENCH_INPUTS": "all", "PIVCO_BENCH_MAX_BYTES": str(args.max_bytes),
                    "PIVCO_VS_C_SAMPLES": str(args.samples), "PIVCO_VS_C_BATCH_MS": str(args.ms),
                    "GLIBC_TUNABLES": "glibc.cpu.hwcaps=-AVX512F,-AVX512VL,-AVX512BW,-AVX512DQ" if tier == "v3" else ""}
            binary = target / "release/examples/vs_c_paired"
            with tsv.open("x") as out, raw.open("x") as err:
                subprocess.run([str(OUT / "pivco-run-pinned"), str(binary)], cwd=ROOT, env=env, stdout=out, stderr=err, check=True)
            assert raw.read_text().splitlines()[0] == "C_PRIMS\t" + prims
            result = summarize(tsv)
            result.update({"source_sha256": h.hexdigest(), "binary_sha256": digest(binary), "cmake_cache_sha256": digest(cache[0]), "rustflags": flags, "c_primitives": prims, "raw_samples": str(raw), "summary_tsv": str(tsv)})
            metadata["runs"][label + ":" + tier] = result
            destination.write_text(json.dumps(metadata, indent=2) + "\n")
            print(label, tier, result["groups"]["all"], flush=True)


if __name__ == "__main__":
    main()
