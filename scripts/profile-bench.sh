#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

# Profile one existing Divan case with the same binary and iteration count throughout.
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: $0 <exact Divan case> <new output directory>" >&2
    exit 2
fi
case_name=$1
out=$2
case ${case_name%%::*} in
    real) package=pivco-bench; bench=real ;;
    bytes) package=pivco; bench=bytes ;;
    *) echo "Expected real::... or bytes::..." >&2; exit 2 ;;
esac
for tool in python3 objdump perf stackcollapse-perf.pl flamegraph.pl; do
    command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
done

export RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native} -C force-frame-pointers=yes"
# Read Cargo's artifact instead of guessing the hash or using a stale target directory.
bin=$(cargo bench --locked -p "$package" --bench "$bench" --no-run \
    --message-format=json-render-diagnostics | python3 -c '
import json, sys
[path] = [item["executable"] for item in map(json.loads, sys.stdin)
          if item.get("executable") and "bench" in item["target"]["kind"]]
print(path)')
# Divan exits successfully on an empty filter. Verify the case and round trip first.
check=$("$bin" --test --exact "$case_name")
if [[ -z $check ]]; then
    echo "No matching case. Check the name and available benchmark data." >&2
    exit 1
fi

mkdir -- "$out"
run=("$bin" --bench --exact "$case_name" --sample-count 1000 --sample-size "${DIVAN_SAMPLE_SIZE:-32}")
{
    git rev-parse HEAD 2>/dev/null || echo "Source archive"
    rustc -Vv
    uname -m
    echo "RUSTFLAGS=$RUSTFLAGS"
    printf '%q ' "${run[@]}"
    echo
} > "$out/build.txt"
"${run[@]}" | tee "$out/timing.txt"
objdump -Cd "$bin" > "$out/assembly.txt"
perf stat -o "$out/counters.txt" -e cycles:u,instructions:u,branches:u,branch-misses:u \
    -- "${run[@]}" >/dev/null
perf record -o "$out/perf.data" -e cpu-clock:u -F 997 --call-graph fp \
    -- "${run[@]}" >/dev/null
perf report -i "$out/perf.data" --stdio --no-children --no-call-graph > "$out/hotspots.txt"
perf script -F -period -i "$out/perf.data" | stackcollapse-perf.pl > "$out/stacks.folded"
flamegraph.pl --title "$case_name" "$out/stacks.folded" > "$out/flamegraph.svg"
