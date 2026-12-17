#!/bin/bash
# Re-runnable AV1 native pipeline. Steps (each skipped when its output exists, except timing):
#   1. build (build.sh), 2. trace every enc/*.ivf with the instrumented dav1d,
#   3. convert traces to dumps/*.pvst and dumps/*.ctxgroup.pvst,
#   4. time msac decode replay + od_ec encode replay (best of REPS) and full dav1d decode
#      (1 thread, best of REPS), serially, and write native.json.
# Env: REPS (default 7), FORCE_TRACE=1 / FORCE_DUMP=1 to regenerate, SKIP_BUILD=1.
set -e
D=/home/user/lab-data/av1
H=$(cd "$(dirname "$0")" && pwd)
REPS=${REPS:-7}
[ -n "$SKIP_BUILD" ] || "$H/build.sh" > $D/build/build.log 2>&1
mkdir -p $D/traces $D/dumps
OUT=$H/native.json
TMP=$(mktemp)
echo "[" > $TMP
first=1
for f in $D/enc/*.ivf; do
  b=$(basename $f .ivf)
  tr=$D/traces/$b.mstr
  if [ -n "$FORCE_TRACE" ] || [ ! -s $tr ]; then
    DAV1D_MSAC_TRACE=$tr $D/build/dav1d-trace/tools/dav1d -q -i $f -o /dev/null --muxer null \
      --threads 1 --framedelay 1
  fi
  if [ -n "$FORCE_DUMP" ] || [ ! -s $D/dumps/$b.pvst ] || [ ! -s $D/dumps/$b.ctxgroup.pvst ] || [ ! -s $D/dumps/$b.dumpinfo.json ]; then
    python3 -I $H/tools/mstr2pvst.py $D/build/cdf_layout.json $tr $D/dumps/$b.pvst \
      $D/dumps/$b.ctxgroup.pvst > $D/dumps/$b.dumpinfo.json
  fi
  rep=$($D/build/msac_replay $tr $REPS)
  full=$($D/build/full_decode $f $REPS)
  [ $first = 1 ] || echo "," >> $TMP
  first=0
  python3 -I - "$f" "$rep" "$full" "$(cat $D/dumps/$b.dumpinfo.json)" >> $TMP <<'PY'
import json, sys
f, rep, full, info = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3]), json.loads(sys.argv[4])
assert rep['native_payload_bytes'] == info['native_payload_bytes']
assert rep['ops'] == info['symbols'] + info['raw_bits']
o = dict(file=f, units=rep['tiles'], native_payload_bytes=rep['native_payload_bytes'],
         symbols=info['symbols'], raw_bits=info['raw_bits'],
         native_entropy_decode_ns=rep['native_entropy_decode_ns'],
         native_entropy_encode_ns=rep['native_entropy_encode_ns'],
         full_decode_ns=full['full_decode_ns'], frames=full['frames'],
         dump=info['dump'], dump_ctxgroup=info['dump'].replace('.pvst', '.ctxgroup.pvst'),
         op_counts={k: rep[k] for k in ('adapt4', 'adapt8', 'adapt16', 'bool_adapt', 'bool_equi',
                                        'bool_fixed', 'hi_tok')},
         decode_replay_mismatches=rep['decode_mismatches'],
         encode_replay_bytes=rep['encode_replay_bytes'],
         encode_replay_bitexact_tiles=rep.get('encode_replay_bitexact_tiles'),
         encode_replay_roundtrip_mismatches=rep['encode_replay_roundtrip_mismatches'],
         msymbols_per_s_decode=round((info['symbols'] + info['raw_bits']) / rep['native_entropy_decode_ns'] * 1e3, 2),
         reps=rep['reps'])
sys.stdout.write(json.dumps(o))
PY
  echo "done $b" >&2
done
echo "]" >> $TMP
python3 -I -c "import json,sys; json.dump(json.load(open(sys.argv[1])), open(sys.argv[2],'w'), indent=1)" $TMP $OUT
rm -f $TMP
echo "wrote $OUT" >&2
