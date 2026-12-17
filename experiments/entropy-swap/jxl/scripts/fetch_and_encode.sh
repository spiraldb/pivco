#!/usr/bin/env bash
# Download source images + third-party .jxl files and encode the JXL test set into
# /home/user/lab-data/jxl/data/. Idempotent.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LAB=/home/user/lab-data/jxl
SRC=$LAB/data/src
EXT=$LAB/data/ext
OUT=$LAB/data/jxl
mkdir -p "$SRC" "$EXT" "$OUT"

# Python with imagecodecs (bundles libjxl 0.13.0 encoder/decoder).
if [ ! -x "$LAB/venv/bin/python" ]; then
  python3 -m venv "$LAB/venv"
  "$LAB/venv/bin/pip" install -q imagecodecs numpy pillow
fi
PY="$LAB/venv/bin/python -I"

for i in 01 03 05 13 20 23; do
  [ -s "$SRC/kodim$i.png" ] || curl -sSfL -o "$SRC/kodim$i.png" "https://r0k.us/graphics/kodak/kodak/kodim$i.png"
done
UA="entropy-research-bot/0.1 (research script)"
[ -s "$SRC/hopetoun_falls.jpg" ] || curl -sSfL -A "$UA" -o "$SRC/hopetoun_falls.jpg" \
  "https://upload.wikimedia.org/wikipedia/commons/3/36/Hopetoun_falls.jpg"
# Synthetic IDE screenshot (text rendered from the vendored jxl-coding source).
[ -s "$SRC/screenshot.png" ] || $PY "$HERE/make_screenshot.py" \
  "$LAB/src/jxl-oxide/crates/jxl-coding/src/lib.rs" "$SRC/screenshot.png"

# Third-party files from the libjxl conformance suite (made by libjxl developers).
for t in bicycles lz77_flower patches cafe progressive noise upsampling; do
  [ -s "$EXT/$t.jxl" ] || curl -sSfL -o "$EXT/$t.jxl" \
    "https://raw.githubusercontent.com/libjxl/conformance/master/testcases/$t/input.jxl"
done

$PY "$HERE/encode.py" "$SRC" "$OUT"
for f in "$EXT"/*.jxl; do d="$OUT/conf_$(basename "$f")"; [ -e "$d" ] || cp "$f" "$d"; done
ls -la "$OUT"
