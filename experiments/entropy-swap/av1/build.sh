#!/bin/bash
# Build dav1d 1.5.5 twice from the same patched tree:
#   build/dav1d-rel   : -O3 -march=native, asm on, tracer compiled out (used for all timings)
#   build/dav1d-trace : -DMSAC_TRACE (records msac ops when DAV1D_MSAC_TRACE=<file> is set)
# plus the replay harness and full-decode timer linked against dav1d-rel's libdav1d.a.
set -e
D=/home/user/lab-data/av1
H=$(cd "$(dirname "$0")" && pwd)
J=${J:-3}
mkdir -p $D/src $D/build
if [ ! -d $D/src/dav1d ]; then
  git clone -q https://code.videolan.org/videolan/dav1d.git $D/src/dav1d
  git -C $D/src/dav1d checkout -q 1.5.5
  git -C $D/src/dav1d apply $H/dav1d-patch/dav1d-1.5.5-msac-trace.patch
fi
command -v meson >/dev/null || pip install meson
S=$D/src/dav1d
[ -d $D/build/dav1d-rel ] || meson setup $D/build/dav1d-rel $S --buildtype=release -Denable_asm=true \
  -Denable_tools=true -Denable_tests=false -Ddefault_library=static -Dc_args="-O3 -march=native"
[ -d $D/build/dav1d-trace ] || meson setup $D/build/dav1d-trace $S --buildtype=release -Denable_asm=true \
  -Denable_tools=true -Denable_tests=false -Ddefault_library=static -Dc_args="-O2 -DMSAC_TRACE"
ninja -C $D/build/dav1d-rel -j$J
ninja -C $D/build/dav1d-trace -j$J
B=$D/build/dav1d-rel
INC="-I$B -I$S -I$S/include -I$B/include -I$B/include/dav1d"
gcc -O3 -march=native -std=gnu11 -Wall $INC $H/tools/msac_replay.c $B/src/libdav1d.a -lpthread -lm -o $D/build/msac_replay
gcc -O3 -march=native -std=gnu11 -Wall $INC $H/tools/full_decode.c $B/src/libdav1d.a -lpthread -lm -o $D/build/full_decode
python3 -I $H/tools/gen_cdf_layout.py $S $B $D/build/cdf_layout.json
