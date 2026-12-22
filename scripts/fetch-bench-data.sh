#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

# Download the real-data benchmark inputs and the C reference into `.bench-data/` (or
# `$PIVCO_BENCH_DATA`). See `scripts/fetch_bench_data.py` for what is fetched.
#
# Uses `uv` when it is installed, otherwise a virtualenv under the data directory.

set -Eeu -o pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
script="$here/fetch_bench_data.py"
export PYTHONDONTWRITEBYTECODE=1

if command -v uv >/dev/null 2>&1; then
    exec uv run --quiet --no-project --script "$script"
fi

data="${PIVCO_BENCH_DATA:-$here/../.bench-data}"
venv="$data/.venv"
if [[ ! -x "$venv/bin/python" ]]; then
    mkdir -p "$data"
    python3 -m venv "$venv"
    "$venv/bin/pip" install --quiet pyarrow==22.0.0 numpy==2.3.5
fi
exec "$venv/bin/python" -EsB "$script"
