#!/usr/bin/env python3
"""Pin, build and measure PR heads and their bases without changing the checkout.

Use a pinned JSON inventory of PR numbers, head SHAs and base SHAs.
Results are local experiments, not CI results from the actual Milan/Sapphire Rapids CPUs.
The v3 wrapper disables runtime AVX-512 dispatch on the AVX-512-capable test host.
The v4 build retains normal runtime dispatch, including optional host extensions.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "target/x86-prs"
TOOLCHAIN = Path(subprocess.check_output(
    ["rustup", "which", "--toolchain", "1.100.0", "cargo"], text=True
).strip()).parent
MODES = ["ph", "pha", "op-ph", "op-pha", "pha-auto", "pha-exact"]
PROFILE_ARGV0 = "pivco-x86-bench"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def tracked_files():
    return subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT
    ).decode().split("\0")[:-1]


def prepare(label, inventory_path, baseline):
    inventory = json.loads(inventory_path.read_text())
    versions = {}
    for pr in inventory:
        version = pr.get("comparison_version", f"pr-{pr['number']}")
        versions[version] = {"sha": pr["head_sha"], "pr": pr["number"]}
        versions[f"base-{pr['base_sha'][:8]}"] = {"sha": pr["base_sha"]}
        if "merge_base_sha" in pr:
            sha = pr["merge_base_sha"]
            versions[f"base-{sha[:8]}"] = {"sha": sha}
    if baseline:
        versions[f"base-{baseline[:8]}"] = {"sha": baseline}
    versions[label] = {"snapshot": "working-tree"}
    old = OUT / "versions.json"
    if old.exists():
        previous = json.loads(old.read_text())
        for name, info in versions.items():
            if name in previous and "sha" in info and previous[name].get("sha") != info["sha"]:
                raise RuntimeError(f"Pinned head changed for {name}; use a fresh comparison directory")
        versions = versions | previous
    profile = (ROOT / "pivco-bench/examples/profile.rs").read_text()
    for name, info in versions.items():
        dst = OUT / "sources" / name
        if dst.exists():
            if name == label:
                # Version labels are immutable once measured. Reusing an old working-tree
                # snapshot after a source edit would silently time different Rust code.
                live = {p.relative_to(ROOT): p.read_bytes() for p in ROOT.glob("src/**/*.rs")}
                frozen = {p.relative_to(dst): p.read_bytes() for p in dst.glob("src/**/*.rs")}
                x86_path = Path("src/simd/x86.rs")
                if x86_path in frozen:
                    frozen[x86_path] = frozen[x86_path].split(
                        b"\n// Local benchmark harness: a v3 binary must not dispatch to host AVX-512."
                    )[0].replace(
                        b"fn features_native_for_bench() -> X86Features {",
                        b"pub(crate) fn features() -> X86Features {",
                    )
                if live != frozen:
                    raise RuntimeError(
                        f"Snapshot {label} already exists with different Rust source; "
                        "use a new label to preserve the measured version."
                    )
            if "source_sha256" not in info:
                digest = hashlib.sha256()
                for path in sorted(dst.glob("src/**/*.rs")):
                    digest.update(str(path.relative_to(dst)).encode())
                    digest.update(path.read_bytes())
                info["source_sha256"] = digest.hexdigest()
            continue
        dst.mkdir(parents=True)
        if "sha" in info:
            subprocess.run(["git", "cat-file", "-e", info["sha"] + "^{commit}"], cwd=ROOT, check=True)
            archive = OUT / "source.tar"
            with archive.open("wb") as handle:
                subprocess.run(["git", "archive", info["sha"]], cwd=ROOT, stdout=handle, check=True)
            with tarfile.open(archive) as handle:
                handle.extractall(dst, filter="data")
            archive.unlink()
        elif info["snapshot"] == "working-tree":
            for rel in tracked_files():
                src = ROOT / rel
                if src.is_file():
                    (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst / rel)
            info["head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        else:
            shutil.copytree(ROOT / info["snapshot"], dst, dirs_exist_ok=True)
        (dst / "examples").mkdir(exist_ok=True)
        (dst / "examples/x86_compare.rs").write_text(profile)
        # A separate compile-time cfg would require changing each historical manifest.
        # Instead the v3-only snapshot wrapper is selected with a normal target_feature cfg.
        x86 = dst / "src/simd/x86.rs"
        code = x86.read_text()
        old_signature = "pub(crate) fn features() -> X86Features {"
        assert code.count(old_signature) == 1, name
        code = code.replace(old_signature, "fn features_native_for_bench() -> X86Features {", 1)
        code += """
// Local benchmark harness: a v3 binary must not dispatch to host AVX-512.
#[inline]
pub(crate) fn features() -> X86Features {
    let f = features_native_for_bench();
    #[cfg(not(target_feature = "avx512f"))]
    { X86Features { avx512: false, avx512_hist: false, avx512_vpopcnt: false,
"""
        if "avx512_base:" in code:
            code += "        avx512_base: false,\n"
        code += """        ..f } }
    #[cfg(target_feature = "avx512f")]
    { f }
}
"""
        x86.write_text(code)
        digest = hashlib.sha256()
        for path in sorted(dst.glob("src/**/*.rs")):
            digest.update(str(path.relative_to(dst)).encode())
            digest.update(path.read_bytes())
            path.touch()  # Git archives carry old timestamps: force Cargo to see this source.
        info["source_sha256"] = digest.hexdigest()
    write_json(old, versions)
    write_json(OUT / "inventory.json", inventory)
    print(f"Prepared {len(versions)} versions", flush=True)


def build(names, tiers, allow_failures=False):
    versions = json.loads((OUT / "versions.json").read_text())
    status_path = OUT / "builds.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    env = os.environ | {"RUSTC": str(TOOLCHAIN / "rustc"), "RUSTDOC": str(TOOLCHAIN / "rustdoc"),
                       "RUSTUP_TOOLCHAIN": "1.100.0", "CARGO_PROFILE_RELEASE_DEBUG": "1"}
    env["PATH"] = str(TOOLCHAIN) + ":" + env["PATH"]
    failures = []
    for tier in tiers:
        env["RUSTFLAGS"] = f"-C target-cpu=x86-64-{tier} -C force-frame-pointers=yes"
        for name, info in versions.items():
            if names and name not in names:
                continue
            binary = OUT / "bin" / f"{name}-{tier}"
            # Cargo can reuse path-package artifacts across sibling workspaces in one
            # target directory. Isolate every version, even when package versions match.
            target = OUT / "build" / tier / name
            env["CARGO_TARGET_DIR"] = str(target)
            key = name + ":" + tier
            if (binary.exists() and status.get(key, {}).get("isolated")
                    and status[key].get("exit_code") == 0
                    and status[key].get("source_sha256") == info["source_sha256"]
                    and status[key].get("features", []) == info.get("features", [])
                    and status[key].get("binary_sha256") == hashlib.sha256(binary.read_bytes()).hexdigest()):
                continue
            log = OUT / "logs" / f"build-{name}-{tier}.txt"
            log.parent.mkdir(parents=True, exist_ok=True)
            manifest = OUT / "sources" / name / "Cargo.toml"
            # The common runner uses only std and the library's real dependencies.
            # Avoid compiling unrelated historical benchmark/property-test dependencies.
            manifest.write_text(re.sub(r"(?ms)^\[dev-dependencies\]\n.*?(?=^\[)", "", manifest.read_text()))
            start = time.monotonic()
            with log.open("w") as handle:
                proc = subprocess.run([str(TOOLCHAIN / "cargo"), "build", "--release", "--offline",
                                       "--manifest-path", str(manifest),
                                       "-p", "pivco", "--example", "x86_compare"]
                                      + (["--features", ",".join(info["features"])] if info.get("features") else []),
                                      cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
            status[key] = {"exit_code": proc.returncode, "seconds": time.monotonic() - start,
                           "source_sha256": info["source_sha256"], "features": info.get("features", []),
                           "log": str(log), "isolated": True}
            if proc.returncode == 0:
                binary.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(target / "release/examples/x86_compare", binary)
                binary.chmod(0o755)
                status[key]["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
            else:
                failures.append(key)
                print(log.read_text()[-2000:], flush=True)
            write_json(status_path, status)
            print(f"Build {key}: {proc.returncode} ({status[key]['seconds']:.1f}s)", flush=True)
    if failures and not allow_failures:
        raise SystemExit("Build failed: " + ", ".join(failures))


def bench(names, tiers, suite, ms, repeats, result_name, modes, operations, inputs):
    # Rust copies argv[0] even when the runner skips it. Version-dependent filename lengths
    # otherwise perturb allocator size classes and the alignment of the timed buffers.
    os.sched_setaffinity(0, {4})
    versions = json.loads((OUT / "versions.json").read_text())
    paths = sorted((ROOT / ".bench-data/bytes").iterdir())
    if inputs:
        paths = [p for p in paths if p.name in inputs]
    elif suite == "screen":
        selected = {"silesia.dickens", "silesia.mozilla", "hits.AdvEngineID.u8", "hits.IsRefresh.u8",
                    "hits.CounterID.u8", "ref.gzip_random.gz"}
        paths = [p for p in paths if p.name in selected]
    assert paths, "No benchmark inputs selected"
    env = os.environ | {"PIVCO_BENCH_WARMUP": "2"}
    # Apply equally to every version: libc must not sneak AVX-512 into the v3 tier.
    rows_path = OUT / (result_name + ".jsonl")
    done = set()
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            row = json.loads(line)
            if row.get("argv0") != PROFILE_ARGV0:
                raise SystemExit("Older argv[0] convention in results; choose a fresh --result name")
            done.add((row["tier"], row["version"], row["input"], row["mode"], row["op"], row["sample"]))
    with rows_path.open("a", buffering=1) as output:
        for tier in tiers:
            env["GLIBC_TUNABLES"] = "glibc.cpu.hwcaps=-AVX512F,-AVX512VL,-AVX512BW,-AVX512DQ" if tier == "v3" else ""
            binaries = {n: OUT / "bin" / f"{n}-{tier}" for n in versions if not names or n in names}
            failed = {n: str(p) for n, p in binaries.items() if not p.exists()}
            if failed:
                if names:
                    raise SystemExit(f"Selected binaries are missing: {failed}")
                print(f"Unbuildable versions (recorded in builds.json): {failed}", flush=True)
            binaries = {n: p for n, p in binaries.items() if p.exists()}
            assert binaries, "No selected version built successfully"
            for path in paths:
                for mode in modes:
                    for op in operations:
                        for sample in range(repeats):
                            order = list(binaries)
                            if sample % 2:
                                order.reverse()
                            for name in order:
                                key = (tier, name, path.name, mode, op, sample)
                                if key in done:
                                    continue
                                def run(n):
                                    proc = subprocess.run([PROFILE_ARGV0, str(path), mode, op, str(n)],
                                                          executable=str(binaries[name]),
                                                          text=True, capture_output=True, env=env)
                                    if proc.returncode:
                                        raise RuntimeError(f"{key}: {proc.stderr}")
                                    fields = proc.stdout.strip().split("\t")
                                    return {"ns": float(fields[6]), "bytes": int(fields[3]),
                                            "encoded_bytes": int(fields[4]), "hash": fields[7]}
                                # Keep each timed sample the same length across versions. Calibration
                                # also checks fixture roundtrips and records exact encoded bytes.
                                initial = run(2)
                                iters = max(3, min(50000, math.ceil(ms * 1e6 / initial["ns"])))
                                measured = run(iters)
                                row = {"tier": tier, "version": name, "input": path.name, "mode": mode,
                                       "op": op, "sample": sample, "iterations": iters,
                                       "argv0": PROFILE_ARGV0, **measured}
                                output.write(json.dumps(row) + "\n")
                        print(f"Measured {tier} {path.name} {mode} {op}", flush=True)


def build_extra(names, tiers):
    versions = json.loads((OUT / "versions.json").read_text())
    env = os.environ | {"RUSTC": str(TOOLCHAIN / "rustc"), "RUSTDOC": str(TOOLCHAIN / "rustdoc"),
                       "RUSTUP_TOOLCHAIN": "1.100.0", "CARGO_PROFILE_RELEASE_DEBUG": "1"}
    env["PATH"] = str(TOOLCHAIN) + ":" + env["PATH"]
    status_path = OUT / "extra-builds.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    for tier in tiers:
        env["RUSTFLAGS"] = f"-C target-cpu=x86-64-{tier} -C force-frame-pointers=yes"
        for name in versions:
            if names and name not in names:
                continue
            if not (OUT / "bin" / f"{name}-{tier}").exists():
                continue
            src = OUT / "sources" / name
            target = OUT / "build" / tier / name
            env["CARGO_TARGET_DIR"] = str(target)
            kinds = {"query": ROOT / "pivco-bench/examples/profile_query.rs"}
            if (src / "src/int").exists():
                kinds["int"] = ROOT / "scripts/profile-int.rs"
            for kind, runner in kinds.items():
                shutil.copyfile(runner, src / "examples" / f"x86_{kind}.rs")
                log = OUT / "logs" / f"build-{name}-{tier}-{kind}.txt"
                with log.open("w") as handle:
                    proc = subprocess.run([str(TOOLCHAIN / "cargo"), "build", "--release", "--offline",
                                           "--manifest-path", str(src / "Cargo.toml"), "-p", "pivco",
                                           "--example", "x86_" + kind]
                                          + (["--features", ",".join(versions[name]["features"])]
                                             if versions[name].get("features") else []), cwd=ROOT, env=env,
                                          stdout=handle, stderr=subprocess.STDOUT)
                key = f"{name}:{tier}:{kind}"
                status[key] = {"exit_code": proc.returncode, "log": str(log),
                               "features": versions[name].get("features", [])}
                if proc.returncode == 0:
                    binary = OUT / "bin" / f"{name}-{tier}-{kind}"
                    shutil.copyfile(target / "release/examples" / ("x86_" + kind), binary)
                    binary.chmod(0o755)
                    status[key]["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
                else:
                    print(log.read_text()[-2000:], flush=True)
                write_json(status_path, status)
                print(f"Build {key}: {proc.returncode}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "build", "extra", "bench"])
    parser.add_argument("--label", default="candidate-1")
    parser.add_argument("--inventory", type=Path,
                        default=ROOT / "benchmarks/x86-2026-12-07/inventory.json")
    parser.add_argument("--baseline", help="Additional local Git commit to snapshot")
    parser.add_argument("--versions", nargs="*")
    parser.add_argument("--allow-build-failures", action="store_true",
                        help="Record known noncompiling historical heads while continuing other builds")
    parser.add_argument("--tiers", nargs="+", default=["v3", "v4"])
    parser.add_argument("--suite", choices=["screen", "all"], default="screen")
    parser.add_argument("--ms", type=float, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--result", default="screen")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--operations", nargs="+", choices=["encode", "decode"], default=["encode", "decode"])
    parser.add_argument("--inputs", nargs="+")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action != "prepare" and args.versions:
        known = json.loads((OUT / "versions.json").read_text())
        unknown = set(args.versions) - known.keys()
        if unknown:
            raise SystemExit("Unknown versions: " + ", ".join(sorted(unknown)))
    if args.action == "prepare":
        prepare(args.label, args.inventory, args.baseline)
    elif args.action == "build":
        build(args.versions, args.tiers, args.allow_build_failures)
    elif args.action == "extra":
        build_extra(args.versions, args.tiers)
    else:
        bench(args.versions, args.tiers, args.suite, args.ms, args.repeats, args.result,
              args.modes, args.operations, args.inputs)


if __name__ == "__main__":
    main()
