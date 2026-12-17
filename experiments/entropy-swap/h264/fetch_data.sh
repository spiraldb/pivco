#!/usr/bin/env bash
# Download raw derf clips + real MP4s and encode H.264 (CABAC, single slice) test streams.
set -euo pipefail
D=${LAB:-/home/user/lab-data/h264}
mkdir -p "$D/raw" "$D/videos"
cd "$D/raw"
B=https://media.xiph.org/video/derf/y4m
[ -f foreman_cif.y4m ] || curl -sS -o foreman_cif.y4m $B/foreman_cif.y4m
# Partial (range) downloads: y4m header + first ~60 / ~30 frames
[ -f ducks_720p_part.y4m ] || curl -sS -r 0-85000000 -o ducks_720p_part.y4m $B/ducks_take_off_420_720p50.y4m
[ -f crowd_1080p_part.y4m ] || curl -sS -r 0-96000000 -o crowd_1080p_part.y4m $B/crowd_run_1080p50.y4m
cd "$D/videos"
[ -f bbb_720_10s.mp4 ] || curl -sS -o bbb_720_10s.mp4 https://test-videos.co.uk/vids/bigbuckbunny/mp4/h264/720/Big_Buck_Bunny_720_10s_10MB.mp4
[ -f sintel_trailer_720p.mp4 ] || curl -sS -o sintel_trailer_720p.mp4 https://download.blender.org/durian/trailer/sintel_trailer-720p.mp4
X="-c:v libx264 -preset medium -x264-params threads=1:sliced-threads=0 -an"
enc() { # in out frames crf
  [ -f "$2" ] || ffmpeg -hide_banner -loglevel error -y -i "$1" -frames:v "$3" $X -crf "$4" "$2"; }
enc ../raw/foreman_cif.y4m      foreman_cif_crf23.h264     300 23
enc ../raw/foreman_cif.y4m      foreman_cif_crf16.h264     300 16
enc ../raw/ducks_720p_part.y4m  ducks_720p_crf23.h264      60  23
enc ../raw/crowd_1080p_part.y4m crowd_1080p_crf23.h264     30  23
ls -la
