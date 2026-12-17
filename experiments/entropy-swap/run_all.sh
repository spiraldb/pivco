#!/usr/bin/env bash
# Final serial measurement: native entropy replays, then pivco on every dump.
# Run on an otherwise idle machine. Results go to /home/user/lab-data/results/.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
R=/home/user/lab-data/results
mkdir -p "$R"
E=$HERE/pivco-eval/target/release/pivco-eval
(cd "$HERE/pivco-eval" && cargo build --release -q)
(cd "$HERE/png" && cargo build --release -q)

echo "== native h264";  REPS=9 "$HERE/h264/run_native.sh" > "$R/native_h264.log" 2>&1
echo "== native av1";   SKIP_BUILD=1 REPS=9 "$HERE/av1/run_native.sh" > "$R/native_av1.log" 2>&1
echo "== native jxl";   RUNS=9 "$HERE/jxl/run_native.sh" > "$R/native_jxl.log" 2>&1

echo "== png"
L=/home/user/lab-data/png
"$HERE/png/target/release/png-lab" --json "$R/png.jsonl" "$L"/raw/*.png > "$R/png.txt" 2>&1

export PIVCO_PACK_AUTO=1
H=/home/user/lab-data/h264/dumps
echo "== pivco h264"
$E --reps 7 --strategies ctx-file,g30 --json "$R/pivco_h264_ctx.jsonl" \
  $H/{foreman_cif_crf23,foreman_cif_crf16,ducks_720p_crf23,crowd_1080p_crf23,bbb_720_10s,sintel_trailer_720p}.ctx.pvst > "$R/pivco_h264_ctx.txt"
$E --reps 7 --strategies ctx-file,g30 --json "$R/pivco_h264_lvl.jsonl" \
  $H/{foreman_cif_crf23,foreman_cif_crf16,ducks_720p_crf23,crowd_1080p_crf23,bbb_720_10s,sintel_trailer_720p}.lvl.pvst > "$R/pivco_h264_lvl.txt"
echo "== pivco aac"
$E --reps 7 --strategies ctx-file,g47 --json "$R/pivco_aac.jsonl" $H/sintel_trailer_720p.aac.pvst > "$R/pivco_aac.txt"
echo "== pivco av1"
A=/home/user/lab-data/av1/dumps
$E --reps 7 --strategies ctx-file,g30 --json "$R/pivco_av1.jsonl" \
  $(ls $A/*.pvst | grep -v ctxgroup) > "$R/pivco_av1.txt"
echo "== pivco jxl"
J=/home/user/lab-data/jxl/dumps
$E --reps 7 --strategies ctx-unit,ctx-file --json "$R/pivco_jxl.jsonl" \
  $(ls $J/*.pvst | grep -v '\.ctx\.pvst') > "$R/pivco_jxl.txt"
$E --reps 7 --strategies ctx-file,k64-file --json "$R/pivco_jxl_ctx.jsonl" \
  $J/*.ctx.pvst > "$R/pivco_jxl_ctx.txt"
echo done
