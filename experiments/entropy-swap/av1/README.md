# AV1 leg: dav1d msac (od_ec multi-symbol range coder)

Native entropy coder: AV1's adaptive multi-symbol arithmetic coder (libaom `od_ec`, dav1d
`msac`). Unit = one tile. Native payload = the tile data bytes handed to `dav1d_msac_init`
(tile size fields and OBU/frame headers excluded).

## Layout

| Path | What |
| --- | --- |
| `fetch_data.sh` | downloads raw clips and real AV1 streams into `/home/user/lab-data/av1/raw`, encodes into `/home/user/lab-data/av1/enc/*.ivf` |
| `build.sh` | clones dav1d 1.5.5, applies the patch, builds `dav1d-rel` and `dav1d-trace`, the replay harness and the full-decode timer |
| `dav1d-patch/dav1d-1.5.5-msac-trace.patch` | instrumentation (adds `src/msac_trace.h`, `src/msac_trace_impl.h`, small hooks in `msac.h`, `msac.c`, `decode.c`) |
| `tools/gen_cdf_layout.py` | parses `src/cdf.h` and compiles a probe to get `offsetof`/dims of every CDF array in `CdfContext` -> `build/cdf_layout.json` |
| `tools/mstr2pvst.py` | trace -> `dumps/<name>.pvst` and `dumps/<name>.ctxgroup.pvst` |
| `tools/msac_replay.c` | native decode replay (dav1d asm msac) + native encode replay (od_ec port) |
| `tools/full_decode.c` | whole dav1d decode, 1 thread, for context |
| `run_native.sh` | the whole pipeline, re-runnable; writes `native.json` |

## Data

Raw clips from Xiph derf (https://media.xiph.org/video/derf/y4m/), range-requested to the first
N frames: `foreman_cif.y4m` (300 frames), `FourPeople_1280x720_60.y4m` (60 frames),
`crowd_run_1080p50.y4m` (30 frames).

Encodes (ffmpeg 6, SVT-AV1 1.7.0, libaom):

| File | Command |
| --- | --- |
| `foreman_cif_svt_p6_crf30.ivf` | `-c:v libsvtav1 -preset 6 -crf 30` |
| `FourPeople_720p_svt_p6_crf30.ivf` | same |
| `crowd_run_1080p_svt_p6_crf30_2tilecols.ivf` | same + `-svtav1-params tile-columns=1` (2 tiles/frame) |
| `foreman_cif_100f_aom_cpu4_crf20.ivf` | first 100 frames, `-c:v libaom-av1 -cpu-used 4 -crf 20 -b:v 0` (107 decoded frames incl. hidden ARFs) |

Real streams produced by others (remuxed to IVF with `-c copy`, not re-encoded):

- `ext_av1-1-b8-03-sizeup.ivf`: libaom conformance vector
  https://storage.googleapis.com/aom-test-data/av1-1-b8-03-sizeup.mkv (20 frames, small).
- `ext_bbb_1080_10s_1MB.ivf`: Big Buck Bunny 1080p 10 s AV1 from
  https://test-videos.co.uk/vids/bigbuckbunny/mp4/av1/1080/Big_Buck_Bunny_1080_10s_1MB.mp4
  (300 frames, 4 tiles/frame).

Netflix Chimera AV1 was not reachable from this machine.

## Instrumentation (dav1d 1.5.5)

With `-DMSAC_TRACE` (only in `build/dav1d-trace`; `build/dav1d-rel` is upstream code):

- `src/msac.h` includes `src/msac_trace.h` at the end, which captures the real entry points
  (`dav1d_msac_decode_symbol_adapt4/8` sse2, `adapt16` avx2 via `s->symbol_adapt16`,
  `bool_adapt`, `bool_equi`, `bool`, `hi_tok` sse2) in static inline wrappers, then redefines
  the macros so every call site in `decode.c`/`recon_tmpl.c` goes through
  `msac_tr_(s, kind, cdf, n, real_call(...), __FILE__, __LINE__)`. `decode_bools`,
  `decode_uniform` and `decode_subexp` are re-expressed as their equi-bool primitives so each
  literal bit is logged, tagged with the caller's file:line. The palette code that takes
  `adapt4/adapt8` as function pointers gets traced function versions. `msac.c` itself is
  compiled without the wrapping.
- `decode.c:setup_tile()` calls `dav1d_msac_trace_tile_begin()` right after
  `dav1d_msac_init()`: copies the tile bytes, the `CdfContext` snapshot (`ts->cdf` after
  `dav1d_cdf_thread_copy`), `disable_cdf_update`.
- Op record: kind, n_symbols, decoded value, call site, CDF offset in u16 units from `&ts->cdf`
  (or `f` for the fixed-probability bool). The tracer maps `MsacContext*` to its tile, so
  interleaved tile columns are fine. Ops whose CDF falls outside `ts->cdf` are counted and
  reported (none seen). Recording is on only if `DAV1D_MSAC_TRACE=<file>` is set; traces are
  produced with `dav1d --threads 1 --framedelay 1`.

## Stream naming (`.pvst`)

Unit name `f<decoded frame idx>/t<tile row>_<tile col>`, `native_bytes` = tile data size.

- `cdf:<field>[i][j]...` (kind 0): one stream per CDF row of dav1d's `CdfContext`, all 82 array
  fields mapped by `offsetof` (e.g. `cdf:coef.base_tok[2][0][17]`, `cdf:m.partition[3][1]`,
  `cdf:mv.comp[1].classes`, `cdf:kfym[0][4]`). Contains adapt4/8/16 symbols, adaptive bools
  (0/1) and `hi_tok` results. `hi_tok` is one symbol of value 3..15 in its `coef.br_tok` stream
  (natively it is 1-4 chained 4-ary msac symbols on that CDF; `br_tok` is only used via hi_tok).
- `bool:partition_gathered_top|left` (kind 0): the non-adaptive `dav1d_msac_decode_bool(f)` at
  right/bottom frame edges whose probability is gathered from the partition CDF.
- `raw:<what>` (kind 1): every equiprobable bit by call site: `coef.ac_sign` (all non-DC
  coefficient signs), `coef.eob_extra`, `coef.golomb_prefix`/`coef.golomb_suffix` (coefficient
  magnitudes >= 15), `cdef_idx`, `delta_q.*`, `delta_lf.*`, `wedge.mask_sign`,
  `lr.wiener_subexp`, `lr.sgrproj_idx`, `lr.sgrproj_subexp`, `pal.*`. The site table is in
  `tools/mstr2pvst.py` and is tied to the patched 1.5.5 line numbers; unknown sites would show
  up as `raw:site<file>_<line>`.
- `*.ctxgroup.pvst`: same symbols, streams merged per CDF array field (all indices stripped,
  e.g. `cdf:coef.base_tok`, `cdf:mv.comp.classes`), order within the merged stream is decode
  order.

Note: coefficient CDFs are in `CdfContext` per frame (initialized from the qindex-dependent
defaults or a reference frame); `[t][p][c]` is tx size class, plane type, context.

## Replay

`msac_replay <trace> [reps]`:

- Decode: per tile, memcpy snapshot to a 64-byte aligned scratch `CdfContext`,
  `dav1d_msac_init(tile bytes, disable_cdf_update)`, then a `switch` over the recorded ops
  calling the same dav1d asm functions with `scratch + off` and the recorded `n_symbols`; every
  decoded value is compared with the recorded one (mismatch count reported, 0 everywhere). Time
  = whole file (all tiles, including CDF copy + init), best of N.
- Encode: port of libaom `aom_dsp/entenc.c` (`od_ec_encode_q15`, `od_ec_encode_bool_q15`,
  `od_ec_enc_normalize`, `od_ec_enc_done`, 32-bit low/precarry variant) with the CDF adaptation
  of dav1d `msac.c` (identical schedule to libaom `update_cdf`: rate = 4 + (count>>4) +
  (nsyms>3)). hi_tok is re-encoded as its chain of 4-ary symbols. The output is decoded again by
  the decode replay (0 mismatches) and compared bytewise with the native tile: every tile of
  every file is reproduced bit-exactly, so `encode_replay_bytes == native_payload_bytes`.
- `full_decode <ivf> [reps]`: libdav1d with `n_threads=1, max_frame_delay=1`, file in memory,
  pictures dropped, first run discarded, best of N.

`native.json` fields per file: the SPEC fields plus `frames`, `op_counts`,
`decode_replay_mismatches`, `encode_replay_bytes`, `encode_replay_bitexact_tiles`,
`msymbols_per_s_decode` (= (symbols + raw_bits) / decode time).
`symbols` = kind-0 symbols in the dump (one per msac call, hi_tok counted once),
`raw_bits` = equiprobable bools.

## Caveats

- The decode replay adds a `switch` dispatch (indirect/branch mispredicts on op kind) and a
  load per op that the real decoder does not have, but omits the real decoder's context
  derivation. Treat it as the cost of the msac engine with a thin driver, about 8-9 ns per op
  here (~105-120 M ops/s).
- hi_tok counts as one symbol in the dump but costs 1-4 msac symbol decodes natively.
- Equiprobable bits still go through the range coder natively (one `bool_equi` per bit); in the
  dump they are kind-1 raw bits.
- Timings in `native.json` from development were taken while other agents were running; rerun
  `run_native.sh` serially for final numbers.
- Traces (`/home/user/lab-data/av1/traces`, ~580 MB) are kept because the replay reads them.
