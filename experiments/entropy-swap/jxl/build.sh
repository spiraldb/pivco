#!/usr/bin/env bash
# Vendor jxl-oxide 0.12.6 into /home/user/lab-data/jxl/src/jxl-oxide, apply the recorder patch, and
# build the recorder (feature `record`) and the replay harness (uninstrumented, target-cpu=native).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LAB=/home/user/lab-data/jxl
TAG=0.12.6
JOBS=${JOBS:-3}
mkdir -p "$LAB/src" "$LAB/build"
if [ ! -d "$LAB/src/jxl-oxide" ]; then
  git clone -q --depth 1 -b "$TAG" https://github.com/tirr-c/jxl-oxide "$LAB/src/jxl-oxide"
  git -C "$LAB/src/jxl-oxide" apply "$HERE/jxl-oxide-record.patch"
fi
CARGO_TARGET_DIR=$LAB/build/recorder cargo build --release -j"$JOBS" --manifest-path "$HERE/recorder/Cargo.toml"
RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=$LAB/build/replay cargo build --release -j"$JOBS" \
  --manifest-path "$HERE/replay/Cargo.toml"
