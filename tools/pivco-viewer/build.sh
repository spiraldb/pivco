#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
#
# Builds dist/pivco-viewer.html: index.html with the WebAssembly module inlined, one file that
# opens from disk or any static host.
set -euo pipefail
cd "$(dirname "$0")"
rustup target add wasm32-unknown-unknown >/dev/null 2>&1 || true
cargo build --release --target wasm32-unknown-unknown
wasm=target/wasm32-unknown-unknown/release/pivco_viewer.wasm
if command -v wasm-opt >/dev/null; then
  wasm-opt -Os --enable-bulk-memory --enable-sign-ext --enable-nontrapping-float-to-int "$wasm" -o target/pivco_viewer.opt.wasm
  wasm=target/pivco_viewer.opt.wasm
fi
mkdir -p dist
python3 - "$wasm" <<'PY'
import base64, sys
wasm = base64.b64encode(open(sys.argv[1], "rb").read()).decode()
page = open("index.html").read()
assert page.count("__PIVCO_WASM_BASE64__") == 1
open("dist/pivco-viewer.html", "w").write(page.replace("__PIVCO_WASM_BASE64__", wasm))
PY
echo "dist/pivco-viewer.html: $(wc -c < dist/pivco-viewer.html) bytes"
