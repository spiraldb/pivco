#!/usr/bin/env bash
# Build the recorder + replay harness, (re)record dumps if needed, and run the native JPEG XL
# entropy replay serially for every file. Writes native.json next to this script.
#
#   ./run_native.sh                 # record missing dumps, time everything
#   RERECORD=1 ./run_native.sh      # re-record all dumps
#   RUNS=9 FULL_RUNS=5 ./run_native.sh
#   FILES="kodim03_d1 conf_cafe" ./run_native.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LAB=/home/user/lab-data/jxl
DATA=$LAB/data/jxl
DUMPS=$LAB/dumps
RUNS=${RUNS:-9}
FULL_RUNS=${FULL_RUNS:-5}
JOBS=${JOBS:-3}
mkdir -p "$DUMPS" "$LAB/build"

[ -d "$DATA" ] && [ -n "$(ls "$DATA" 2>/dev/null)" ] || "$HERE/scripts/fetch_and_encode.sh"
[ -d "$LAB/src/jxl-oxide" ] || "$HERE/build.sh"

CARGO_TARGET_DIR=$LAB/build/recorder cargo build --release -q -j"$JOBS" \
  --manifest-path "$HERE/recorder/Cargo.toml"
RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=$LAB/build/replay cargo build --release -q -j"$JOBS" \
  --manifest-path "$HERE/replay/Cargo.toml"
REC=$LAB/build/recorder/release/jxl-recorder
REP=$LAB/build/replay/release/jxl-replay

if [ -n "${FILES:-}" ]; then
  stems=$FILES
else
  stems=$(cd "$DATA" && ls *.jxl | sed 's/\.jxl$//')
fi

out=$(mktemp)
for s in $stems; do
  if [ -n "${RERECORD:-}" ] || [ ! -s "$DUMPS/$s.rec" ]; then
    JXL_REC=1 "$REC" "$DATA/$s.jxl" "$DUMPS" "$s"
  fi
  "$REP" "$DUMPS/$s.rec" "$DATA/$s.jxl" "$RUNS" "$FULL_RUNS" >> "$out"
done

libjxl=$(mktemp)
if [ -x "$LAB/venv/bin/python" ]; then
  (cd "$DATA" && "$LAB/venv/bin/python" -I "$HERE/scripts/libjxl_decode_time.py" "$FULL_RUNS" \
    $(for s in $stems; do echo "$s.jxl"; done)) > "$libjxl"
fi

python3 -I - "$out" "$libjxl" "$DUMPS" "$HERE/native.json" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
lib = {}
for l in open(sys.argv[2]):
    if l.strip():
        d = json.loads(l); lib[d["file"]] = d["libjxl_full_decode_ns"]
for r in rows:
    r["libjxl_full_decode_ns"] = lib.get(r["file"])
    stem = r["file"][:-4]
    meta = json.load(open(f"{sys.argv[3]}/{stem}.meta.json"))
    r["dump"] = f"{sys.argv[3]}/{stem}.pvst"
    r["dump_ctx"] = f"{sys.argv[3]}/{stem}.ctx.pvst"
    r["coders"] = sorted({s["coder"] for s in meta["specs"] if s["used"]})
    r["lz77_tokens"] = meta["lz77_len_tokens"] + meta["lz77_dist_tokens"]
json.dump(rows, open(sys.argv[4], "w"), indent=1)
print(f"{'file':28s} {'payload':>9s} {'hdr':>6s} {'symbols':>9s} {'rawbits':>9s} {'dec ms':>8s} {'Mtok/s':>7s} {'enc ms':>8s} {'exact':>5s} {'full ms':>8s} {'libjxl':>8s}")
for r in rows:
    lj = r["libjxl_full_decode_ns"]
    print(f"{r['file']:28s} {r['native_payload_bytes']:9d} {r['native_header_bytes']:6d} {r['symbols']:9d} {r['raw_bits']:9d} "
          f"{r['native_entropy_decode_ns']/1e6:8.2f} {r['decode_mtokens_per_s']:7.1f} {r['native_entropy_encode_ns']/1e6:8.2f} "
          f"{r['encode_replay_bitexact_units']:2d}/{r['units']:<2d} {r['full_decode_ns']/1e6:8.1f} {(lj or 0)/1e6:8.1f}")
EOF
rm -f "$out" "$libjxl"
