#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

set -euo pipefail

backend=${1:?expected a SIMD backend}
out=${2:?expected a new results directory}
block=${3:-16384}
mode=${4:-pha}
data=${PIVCO_BENCH_DATA:-.bench-data}/bytes
inputs=("$data"/{hits.OS.u8,hits.Robotness.u8,ref.json_api.json,ref.csv_numeric.csv,hits.URL,silesia.dickens})
args=("${inputs[@]}" --backend "$backend" --block "$block" --mode "$mode")

mkdir "$out"
python3 -B tools/oracle/oracle.py search "${args[@]}" --pin "$out/pins" --store "$out/store"
python3 -B tools/oracle/refine.py "${args[@]}" --against "$out/pins" --out "$out/refined"
python3 -B tools/oracle/budgets.py "${args[@]}" --against "$out/refined/trials" --out "$out/budgets"
python3 -B tools/oracle/gaps.py "$out/budgets" --jsonl "$out/gaps.jsonl" | tee "$out/table.md"
{
    echo
    python3 -B tools/oracle/ranking.py "$out/budgets" --jsonl "$out/ranking.jsonl" --summary
    echo
    python3 -B tools/oracle/ranking.py "$out/budgets" --model column --jsonl "$out/column-ranking.jsonl" --summary
} | tee -a "$out/table.md"
