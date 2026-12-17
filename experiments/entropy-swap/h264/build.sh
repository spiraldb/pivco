#!/usr/bin/env bash
# Build: (1) stock FFmpeg 7.1 (inline asm on) = timing reference + headers/libs for the harness,
#        (2) patched FFmpeg 7.1 recording build (inline asm off so the generic C CABAC with the
#            recording hooks is used; recording only when PVST_H264_LOG / PVST_AAC_LOG is set),
#        (3) h264tool / aactool harnesses.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
D=${LAB:-/home/user/lab-data/h264}
J=${JOBS:-3}
mkdir -p "$D/src" "$D/build"
cd "$D/src"
[ -f ffmpeg-7.1.tar.xz ] || curl -sSL -o ffmpeg-7.1.tar.xz https://ffmpeg.org/releases/ffmpeg-7.1.tar.xz
[ -d ffmpeg-7.1 ] || tar xf ffmpeg-7.1.tar.xz
if [ ! -d ffmpeg-7.1-rec ]; then
  mkdir ffmpeg-7.1-rec && tar xf ffmpeg-7.1.tar.xz -C ffmpeg-7.1-rec --strip-components=1
  (cd ffmpeg-7.1-rec && patch -p1 < "$HERE/ffmpeg-patch/pvst-record.patch")
fi
CONF="--disable-everything --enable-decoder=h264,aac --enable-parser=h264,aac
 --enable-demuxer=mov,h264,aac --enable-protocol=file --disable-programs --enable-ffmpeg
 --enable-muxer=null --enable-encoder=wrapped_avframe
 --enable-filter=aformat,anull,format,null,scale,aresample --disable-doc --disable-debug"
if [ ! -x "$D/build/clean/ffmpeg" ]; then
  mkdir -p "$D/build/clean" && cd "$D/build/clean"
  "$D/src/ffmpeg-7.1/configure" $CONF --extra-cflags="-O3 -march=native" > conf.log
  make -j$J > make.log 2>&1
fi
if [ ! -x "$D/build/rec/ffmpeg" ]; then
  mkdir -p "$D/build/rec" && cd "$D/build/rec"
  "$D/src/ffmpeg-7.1-rec/configure" $CONF --disable-inline-asm --extra-cflags="-O2" > conf.log
  make -j$J > make.log 2>&1
fi
C="$D/build/clean"; S="$D/src/ffmpeg-7.1"
CFLAGS="-O3 -march=native -no-pie -I$C -I$S -Wall -Wno-unused-function -Wno-unused-variable"
LIBS="$C/libavcodec/libavcodec.a $C/libavutil/libavutil.a -lm -lpthread"
gcc $CFLAGS -o "$D/build/h264tool" "$HERE/h264tool.c" $LIBS
gcc $CFLAGS -o "$D/build/aactool" "$HERE/aactool.c" $LIBS
for v in clean rec; do
  R=""; [ $v = rec ] && R=-DRECORD
  B="$D/build/$v"
  gcc -O2 -no-pie $R -I$B -I$S -o "$D/build/fulldec_$v" "$HERE/fulldec.c" $B/libavformat/libavformat.a \
    $B/libavcodec/libavcodec.a $B/libswresample/libswresample.a $B/libavutil/libavutil.a -lm -lpthread -lz
done
echo built
