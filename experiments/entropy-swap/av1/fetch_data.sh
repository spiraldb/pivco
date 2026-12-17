#!/bin/bash
# Download raw derf clips (range-requested to the first N frames) and real AV1 streams
# into /home/user/lab-data/av1/raw, then encode with ffmpeg into /home/user/lab-data/av1/enc.
set -e
D=/home/user/lab-data/av1
mkdir -p $D/raw $D/enc
cd $D/raw
# y4m_head URL OUT NFRAMES W H  (4:2:0 8-bit: frame = "FRAME\n" + W*H*3/2)
y4m_head() {
  [ -s "$2" ] && return 0
  local hdr; hdr=$(curl -sSfL -r 0-200 "$1" | head -c 200 | head -n1)
  local hl=$(( ${#hdr} + 1 ))
  local n=$(( hl + $3 * (6 + $4 * $5 * 3 / 2) ))
  curl -sSfL --retry 3 -r 0-$((n-1)) -o "$2.part" "$1"
  [ "$(stat -c %s "$2.part")" = "$n" ] && mv "$2.part" "$2"
}
y4m_head https://media.xiph.org/video/derf/y4m/foreman_cif.y4m foreman_cif.y4m 300 352 288
y4m_head https://media.xiph.org/video/derf/y4m/FourPeople_1280x720_60.y4m FourPeople_720p_60f.y4m 60 1280 720
y4m_head https://media.xiph.org/video/derf/y4m/crowd_run_1080p50.y4m crowd_run_1080p_30f.y4m 30 1920 1080
# Real AV1 streams produced by others
[ -s av1-1-b8-03-sizeup.mkv ] || curl -sSfL -o av1-1-b8-03-sizeup.mkv https://storage.googleapis.com/aom-test-data/av1-1-b8-03-sizeup.mkv
[ -s Big_Buck_Bunny_1080_10s_1MB_av1.mp4 ] || curl -sSfL -o Big_Buck_Bunny_1080_10s_1MB_av1.mp4 https://test-videos.co.uk/vids/bigbuckbunny/mp4/av1/1080/Big_Buck_Bunny_1080_10s_1MB.mp4

# Encodes (ffmpeg with libsvtav1 / libaom-av1), at most 3 threads.
cd $D/enc
enc() { local out=$1; shift; [ -s "$out" ] || ffmpeg -nostdin -loglevel error -y "$@" -f ivf "$out"; }
enc foreman_cif_svt_p6_crf30.ivf -i $D/raw/foreman_cif.y4m -c:v libsvtav1 -preset 6 -crf 30 -svtav1-params lp=3
enc FourPeople_720p_svt_p6_crf30.ivf -i $D/raw/FourPeople_720p_60f.y4m -c:v libsvtav1 -preset 6 -crf 30 -svtav1-params lp=3
enc crowd_run_1080p_svt_p6_crf30_2tilecols.ivf -i $D/raw/crowd_run_1080p_30f.y4m -c:v libsvtav1 -preset 6 -crf 30 -svtav1-params lp=3:tile-columns=1
# real streams: remux only (no re-encode) to IVF
[ -s ext_av1-1-b8-03-sizeup.ivf ] || ffmpeg -nostdin -loglevel error -y -i $D/raw/av1-1-b8-03-sizeup.mkv -c copy -f ivf ext_av1-1-b8-03-sizeup.ivf
[ -s ext_bbb_1080_10s_1MB.ivf ] || ffmpeg -nostdin -loglevel error -y -i $D/raw/Big_Buck_Bunny_1080_10s_1MB_av1.mp4 -c:v copy -an -f ivf ext_bbb_1080_10s_1MB.ivf
enc foreman_cif_100f_aom_cpu4_crf20.ivf -i $D/raw/foreman_cif.y4m -frames:v 100 -c:v libaom-av1 -cpu-used 4 -crf 20 -b:v 0 -threads 3
