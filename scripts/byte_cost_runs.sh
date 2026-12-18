#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
set -euo pipefail

# Keep both instruction sets on one logical CPU. Record what the guest
# actually exposes, including the x86 family/model/stepping or Arm MIDR.
cpu=2
mkdir results
{
  lscpu
  lscpu --caches
  rustc -vV
  grep -E '^(vendor_id|cpu family|model|stepping|CPU (implementer|variant|part|revision))\s*:' /proc/cpuinfo | sort -u
} >results/cpu.txt
case $(uname -m) in
  x86_64)
    grep -q GenuineIntel results/cpu.txt
    modes=(avx2 avx512)
    ;;
  aarch64)
    grep -qw sve /proc/cpuinfo
    echo "SVE vector bytes: $(cat /proc/sys/abi/sve_default_vector_length)" >>results/cpu.txt
    modes=(neon neon-sve)
    ;;
  *) exit 1 ;;
esac

sides=(head)
if [[ $GITHUB_EVENT_NAME == pull_request ]] && git cat-file -e HEAD^1:src/tests/cost_runs.rs 2>/dev/null; then
  git worktree add --detach "$RUNNER_TEMP/base" HEAD^1
  cp src/tests/cost_runs.rs "$RUNNER_TEMP/base/src/tests/"
  sides+=(base)
fi

# Finish all builds before taking the first sample.
for mode in "${modes[@]}"; do
  case $mode in
    avx2)     flags="-C target-cpu=x86-64-v3" ;;
    avx512)   flags="-C target-cpu=x86-64-v4" ;;
    neon)     flags="-C target-cpu=neoverse-v1 -C target-feature=-sve" ;;
    neon-sve) flags="-C target-cpu=neoverse-v1 -C target-feature=+sve" ;;
  esac
  echo "$mode $flags" >>results/cpu.txt
  mkdir "results/$mode"
  for side in "${sides[@]}"; do
    (
      if [[ $side == base ]]; then cd "$RUNNER_TEMP/base"; fi
      bin=$(RUSTFLAGS="$flags" cargo test --locked -p pivco --release --features std --lib --no-run --message-format=json |
        jq -r 'select(.executable != null and .profile.test) | .executable')
      test -x "$bin"
      cp "$bin" "$RUNNER_TEMP/$mode-$side"
    )
  done
done

# Alternate which ISA goes first independently of revision and layout order.
# All eight combinations occur once. Allow the CPU to settle between processes.
sleep 10
for i in {0..7}; do
  order=("${modes[@]}")
  revisions=("${sides[@]}")
  if (( i & 1 )); then order=("${modes[1]}" "${modes[0]}"); fi
  if (( i & 2 && ${#sides[@]} == 2 )); then revisions=(base head); fi
  unset PIVCO_COST_REVERSE
  if (( (i ^ (i >> 2)) & 1 )); then export PIVCO_COST_REVERSE=1; fi
  for mode in "${order[@]}"; do
    for side in "${revisions[@]}"; do
      echo "Round $((i+1)), $mode $side"
      export PIVCO_COST_TARGET=$mode
      export PIVCO_COST_OUTPUT="results/$mode/$side-$((i+1)).csv"
      taskset -c "$cpu" "$RUNNER_TEMP/$mode-$side" --ignored --exact tests::cost_runs::sweep
      test -s "$PIVCO_COST_OUTPUT"
      sleep 2
    done
  done
done

for mode in "${modes[@]}"; do
  # Match the generated cases and actual wire sizes across instruction sets.
  cut -d, -f2-9 "results/$mode/head-1.csv" >"results/$mode/blocks.txt"
  cmp "results/${modes[0]}/blocks.txt" "results/$mode/blocks.txt"
  python3 scripts/byte_cost_report.py "results/$mode" results | tee -a "$GITHUB_STEP_SUMMARY"
done
