#!/usr/bin/env python3
"""Check both directions of byte-stream compatibility with the specified immutable snapshots."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "target/x86-prs"
TOOLCHAIN = Path(subprocess.check_output(
    ["rustup", "which", "--toolchain", "1.100.0", "cargo"], text=True
).strip()).parent
MODES = ["ph", "pha", "op-ph", "op-pha", "pha-auto", "pha-exact"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--baseline", required=True)
    args = parser.parse_args()
    candidate = args.candidate
    baseline = args.baseline
    versions = [baseline, candidate]
    env = os.environ | {"RUSTC": str(TOOLCHAIN / "rustc"), "RUSTDOC": str(TOOLCHAIN / "rustdoc"),
                       "RUSTUP_TOOLCHAIN": "1.100.0", "CARGO_PROFILE_RELEASE_DEBUG": "1",
                       "PIVCO_BENCH_WARMUP": "0", "PIVCO_BENCH_MAX_BYTES": str(512 << 10)}
    env["PATH"] = str(TOOLCHAIN) + ":" + env["PATH"]
    env.pop("PIVCO_BENCH_ENCODED_INPUT", None)
    env.pop("PIVCO_BENCH_ENCODED_OUTPUT", None)
    report = {"candidate": candidate, "builds": [], "cross_reads": []}
    runner = ROOT / "pivco-bench/examples/profile.rs"
    for version in versions:
        src = OUT / "sources" / version
        shutil.copyfile(runner, src / "examples/x86_compat.rs")
        for tier in ["v3", "v4"]:
            target = OUT / "build" / tier / version
            env["CARGO_TARGET_DIR"] = str(target)
            env["RUSTFLAGS"] = f"-C target-cpu=x86-64-{tier} -C force-frame-pointers=yes"
            with (OUT / "logs" / f"compat-{version}-{tier}.txt").open("w") as handle:
                subprocess.run([str(TOOLCHAIN / "cargo"), "build", "--release", "--offline",
                                "--manifest-path", str(src / "Cargo.toml"), "-p", "pivco",
                                "--example", "x86_compat"], env=env, stdout=handle,
                               stderr=subprocess.STDOUT, check=True)
            binary = OUT / "bin" / f"{version}-{tier}-compat"
            shutil.copyfile(target / "release/examples/x86_compat", binary)
            binary.chmod(0o755)
            report["builds"].append({"version": version, "tier": tier,
                                     "sha256": hashlib.sha256(binary.read_bytes()).hexdigest()})
    for writer in versions:
        reader = candidate if writer == baseline else baseline
        for path in sorted((ROOT / ".bench-data/bytes").iterdir()):
            for mode in MODES:
                fixture = OUT / "compat-fixtures" / writer / (path.name + "." + mode)
                fixture.parent.mkdir(parents=True, exist_ok=True)
                write_env = env | {"PIVCO_BENCH_ENCODED_OUTPUT": str(fixture)}
                subprocess.run(["taskset", "-c", "4", str(OUT / "bin" / f"{writer}-v3-compat"),
                                str(path), mode, "decode", "1"], env=write_env,
                               stdout=subprocess.DEVNULL, check=True)
                for tier in ["v3", "v4"]:
                    read_env = env | {"PIVCO_BENCH_ENCODED_INPUT": str(fixture)}
                    subprocess.run(["taskset", "-c", "4", str(OUT / "bin" / f"{reader}-{tier}-compat"),
                                    str(path), mode, "decode", "1"], env=read_env,
                                   stdout=subprocess.DEVNULL, check=True)
                    report["cross_reads"].append({"writer": writer, "reader": reader, "tier": tier,
                                                   "input": path.name, "mode": mode,
                                                   "encoded_bytes": fixture.stat().st_size,
                                                   "sha256": hashlib.sha256(fixture.read_bytes()).hexdigest()})
            print(f"Compatibility passed: {writer} -> {reader}, both tiers, {path.name}", flush=True)
    (OUT / "compatibility.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Passed {len(report['cross_reads'])} cross-version reads", flush=True)


if __name__ == "__main__":
    main()
