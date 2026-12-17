#!/usr/bin/env bash
# Record (once), dump .pvst (once) and time the native entropy decode/encode replays and the
# full single-threaded FFmpeg decode for every H.264 stream and AAC track. Re-runnable: set
# FORCE=1 to re-record and re-dump. REPS (default 9) = best-of count.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
D=${LAB:-/home/user/lab-data/h264}
REPS=${REPS:-9}
B=$D/build
mkdir -p "$D/logs" "$D/dumps" "$D/results"
OUT=$D/results/native.jsonl
: > "$OUT"
for f in foreman_cif_crf23.h264 foreman_cif_crf16.h264 ducks_720p_crf23.h264 crowd_1080p_crf23.h264 \
         bbb_720_10s.mp4 sintel_trailer_720p.mp4; do
  v=$D/videos/$f
  [ -f "$v" ] || { echo "missing $v" >&2; continue; }
  stem=${f%.*}
  # ---- H.264 video
  log=$D/logs/$stem.h264log
  if [ ! -s "$log" ] || [ -n "${FORCE:-}" ]; then
    PVST_H264_LOG=$log "$B/fulldec_rec" "$v" v 1 > /dev/null
  fi
  prefix=$D/dumps/$stem
  [ -f "$prefix.ctx.pvst" ] && [ -z "${FORCE:-}" ] && prefix=-
  rep=$("$B/h264tool" "$log" "$f" "$prefix" "$REPS")
  full=$("$B/fulldec_clean" "$v" v "$REPS")
  echo "{\"replay\": $rep, \"full\": $full, \"track\": \"h264\"}" >> "$OUT"
  echo "$rep"
  # ---- AAC audio (MP4s with an audio track)
  if [ "${f##*.}" = mp4 ] && ffprobe -v error -select_streams a -show_entries stream=codec_name -of csv=p=0 "$v" | grep -q aac; then
    alog=$D/logs/$stem.aaclog
    if [ ! -s "$alog" ] || [ -n "${FORCE:-}" ]; then
      PVST_AAC_LOG=$alog "$B/fulldec_rec" "$v" a 1 > /dev/null
    fi
    prefix=$D/dumps/$stem.aac
    [ -f "$prefix.pvst" ] && [ -z "${FORCE:-}" ] && prefix=-
    rep=$("$B/aactool" "$alog" "$f#aac" "$prefix" "$REPS")
    full=$("$B/fulldec_clean" "$v" a "$REPS")
    echo "{\"replay\": $rep, \"full\": $full, \"track\": \"aac\"}" >> "$OUT"
    echo "$rep"
  fi
done
python3 -I "$HERE/make_native_json.py" "$OUT" "$D" > "$HERE/native.json"
cp "$HERE/native.json" "$D/results/native.json"
echo "wrote $HERE/native.json"
