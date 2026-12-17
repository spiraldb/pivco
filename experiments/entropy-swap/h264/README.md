# H.264 (CABAC) and MP4 (H.264 + AAC) leg of the entropy-swap experiment

See `../SPEC.md` for the method and the `.pvst` format. Everything large lives in
`/home/user/lab-data/h264/` (`raw/`, `videos/`, `src/`, `build/`, `logs/`, `dumps/`, `results/`).

## Steps

```
./fetch_data.sh     # download sources, encode the x264 test streams
./build.sh          # stock + recording FFmpeg 7.1 builds, harnesses (make -j3)
./run_native.sh     # record (once), dump .pvst (once), time replays, write native.json
```

`run_native.sh` is re-runnable: recordings and dumps are reused unless `FORCE=1`, the timings
are always re-measured (`REPS`, default 9, best-of). It writes `native.json` here and in
`/home/user/lab-data/h264/results/`.

## Data

| file | source | notes |
| --- | --- | --- |
| `foreman_cif_crf23.h264` | https://media.xiph.org/video/derf/y4m/foreman_cif.y4m | 300 frames, 352x288 |
| `foreman_cif_crf16.h264` | same | high quality (CRF 16) |
| `ducks_720p_crf23.h264` | https://media.xiph.org/video/derf/y4m/ducks_take_off_420_720p50.y4m | first 60 frames (HTTP range download) |
| `crowd_1080p_crf23.h264` | https://media.xiph.org/video/derf/y4m/crowd_run_1080p50.y4m | first 30 frames (HTTP range download) |
| `bbb_720_10s.mp4` | https://test-videos.co.uk/vids/bigbuckbunny/mp4/h264/720/Big_Buck_Bunny_720_10s_10MB.mp4 | real MP4, H.264 High, 8.2 Mbit/s, no audio track |
| `sintel_trailer_720p.mp4` | https://download.blender.org/durian/trailer/sintel_trailer-720p.mp4 | real MP4, H.264 High + AAC-LC 126 kbit/s, 52 s |

The derf clips are encoded with the system ffmpeg (libx264, `-preset medium -crf 23|16
-x264-params threads=1:sliced-threads=0`): High profile, CABAC, one slice per frame. Both
downloaded MP4s turned out to be CABAC with one slice per frame (every recorded slice is CABAC;
a CAVLC slice would not be recorded at all).

## Builds

* `build/clean`: unmodified FFmpeg 7.1 (`--disable-everything --enable-decoder=h264,aac ...`,
  `-O3 -march=native`, x86 inline asm and nasm on). Used for the full-decode timing and as the
  header/library base of the replay harnesses, so the harness calls the same inline-asm
  `get_cabac_inline_x86` / `get_cabac_bypass_x86` / `get_cabac_bypass_sign_x86` as the real
  decoder.
* `build/rec`: FFmpeg 7.1 + `ffmpeg-patch/pvst-record.patch`, configured with
  `--disable-inline-asm`. The patch hooks the generic C CABAC functions, and the inline-asm ones
  (including `decode_significance_x86` / `decode_significance_8x8_x86`, which inline
  `BRANCHLESS_GET_CABAC` directly) must not be used to catch every bin. Without asm, the
  significance map goes through the generic `DECODE_SIGNIFICANCE`, which uses `get_cabac`.
  CABAC decoding is deterministic, so the recorded bins are those of the asm decoder, and the
  replay checks this. Recording happens only when `PVST_H264_LOG` / `PVST_AAC_LOG` is set (global
  flags `ff_pvst_h264_on` / `ff_pvst_aac_on`). Timings never use this build.

## Instrumentation (pvst-record.patch)

H.264:
* `cabac_functions.h`: `get_cabac_inline` (all `get_cabac`, `get_cabac_noinline` and the
  `get_cabac_cbf_ctx` call sites go through it) records `(ctx = state - sl->cabac_state, bin)`.
  `get_cabac_bypass`, `get_cabac_bypass_sign` (bin = sign bit) and `get_cabac_terminate`
  (end_of_slice and the I_PCM mb_type bin) record their bins. `h264_cabac.c` has no other bin
  reader once inline asm is off. The MVD, coefficient-level suffix and sign paths all use these
  functions.
* `h264_slice.c`: after `ff_h264_init_cabac_states`, records the 1024 initial state bytes, the
  CABAC payload (`bytestream_start` to `bytestream_end`, plus 16 bytes look-ahead), slice type,
  frame_num and POC.
* `h264_cabac.c`: an I_PCM CABAC re-init is recorded as a re-init op with its byte offset. None
  occur in these files.

AAC (`aac/aacdec.c`, `aac/aacdec_proc_template.c`):
* Each spectral `GET_VLC` records `(codebook, codeword index)`. FFmpeg's VLC returns
  `ff_aac_codebook_vector_idx`, which the recorder maps back to the codeword index; it checks
  that the map is unique. It also records the sign bits (`SHOW_UBITS(nnz)`), the escape prefix
  and mantissa bits, and the bit position at the start of each band.
* `decode_scalefactors`: records each `get_vlc2(ff_vlc_scalefactors)` index (0..120), the 9-bit
  raw noise-energy start value and the start bit position.
* `get_bits_count` deltas around `decode_scalefactors` and `decode_spectrum_and_dequant` give
  the per-frame scalefactor and spectral bit counts.
* Coupling-channel gain scalefactors (`aacdec_proc_template.c`, CCE) and SBR/PS Huffman are not
  instrumented. Sintel is plain AAC-LC with no CCE.

`fulldec.c` is the decode driver for both builds. It preloads the packets and decodes them
single-threaded. In the recording build it switches recording on only after
`avformat_find_stream_info`, because the probe decoder decodes the first frame a second time.

## Dumps (`/home/user/lab-data/h264/dumps/`)

H.264: one unit = one slice, `native_bytes` = CABAC payload bytes. The payload runs from the
first byte after the byte-aligned slice header to the end of the RBSP, including the
rbsp_stop_one_bit byte. FFmpeg's `size_bits` drops that byte when it is a lone `0x80`, and the
harness adds it back. These bytes are unescaped: emulation-prevention bytes are excluded and are
listed per file in `native.json` (`emulation_prevention_bytes_in_slices`). They are tiny except
in Sintel (2814 bytes, 0.04 %). A pivco payload placed in a NAL would also need EPB.

* `<stem>.ctx.pvst`: `ctx:<idx>` (kind 0, bins 0/1, idx = FFmpeg/spec ctxIdx 0..1023),
  `ctx:term` (end_of_slice and I_PCM terminate bins) and `bypass` (kind 1, all bypass bits:
  coefficient signs, coeff_abs_level EG0 suffixes, MVD suffixes and signs).
* `<stem>.se.pvst`: the same bins grouped by syntax element `se:<name>`, using spec ctxIdx
  ranges (field-coded and 4:4:4 ranges included): mb_type, mb_skip, sub_mb_type, mvd_x, mvd_y,
  ref_idx, mb_qp_delta, intra_chroma_pred, prev_intra_pred_flag, rem_intra_pred, mb_field,
  cbp_luma, cbp_chroma, coded_block_flag, significant_coeff, last_significant,
  coeff_abs_level_m1, end_of_slice, transform_8x8. `bypass` is unchanged.
* `<stem>.lvl.pvst`: like `se`, but the context-coded prefix of every coeff_abs_level_minus1 is
  one symbol, its TU value 0..14, in `lvl:abs:ctx<ctxIdx of the first bin>`. The EG0 suffix
  (value >= 14) stays in `bypass`.

AAC (`<stem>.aac.pvst`): one unit = one raw_data_block (one MP4 audio sample).
`native_bytes` = ceil((scalefactor bits + spectral bits) / 8) for the frame, where spectral bits
include the sign and escape bits.
* `aac:cb1`..`aac:cb11` (kind 0): codeword index in the codebook's table (cb1-6: 0..80,
  cb7-8: 0..63, cb9-10: 0..168).
* cb11 has 289 entries. The token is `min(idx, 255)` in `aac:cb11`; for `idx >= 255`, 6 raw bits
  `idx - 255` (0..33) go to `aac:cb11_ext` (kind 1).
* `aac:sf` (kind 0): scalefactor/intensity/noise delta codeword index 0..120.
* `aac:sf_raw` (kind 1): 9-bit noise-energy start values.
* `aac:sign` and `aac:esc` (kind 1): sign bits, and escape prefix and mantissa bits, in read
  order.

Raw values are written into kind-1 streams MSB-first in read order, packed LSB-first.

## Replay harnesses

* `h264tool` (stock headers and libs): per slice, `ff_init_cabac_decoder` on the recorded
  payload and a memcpy of the recorded 1024 states, then a loop over the recorded ops calling
  the inline-asm `get_cabac_inline`, `get_cabac_bypass`, `get_cabac_bypass_sign` and
  `get_cabac_terminate`. Every decoded bin is compared with the recorded one; a mismatch fails
  the run. The time is the whole file, best of REPS, and includes the op dispatch (load, switch,
  compare) and the per-slice init.
* The encode replay in `h264tool` is the x264 CABAC encoder algorithm
  (`x264_cabac_encode_decision_c`, bypass, terminate, flush, outstanding-byte carry handling)
  with FFmpeg's rangeLPS and transition tables. It runs from the recorded initial states, and
  its output is decoded again with the replay decoder. `encode_replay_bytes` is compared with
  `native_payload_bytes`.
* `aactool`: for each frame, it sets the bit reader to each recorded scalefactor-section or band
  start and re-reads every codeword with FFmpeg's `get_vlc2` and its own tables
  (`ff_vlc_spectral`, `ff_vlc_scalefactors`), plus the sign and escape bits with `get_bits`,
  checking every value. It does not dequantise. FFmpeg's real loop uses one `OPEN_READER` cache
  per band, so this replay is somewhat slower per symbol than the real thing. The encode replay
  writes the codewords with `ff_aac_spectral_codes/bits` and `ff_aac_scalefactor_code/bits` and
  the raw bits with `put_bits`. The bit total must equal the recorded bit count exactly.
* `fulldec_clean <file> v|a REPS`: the whole FFmpeg decoder (single thread, packets in memory),
  for context.

## Caveats

* The dumps keep the CABAC adaptive-context information as stream identity only (one stream
  per ctxIdx). The bin order within a ctx stream is decode order. The state evolution is not in
  the dump.
* The decode replay drives the engine from a stored op list rather than the syntax parser. It
  therefore omits the parser's control flow (context selection from neighbours) and adds a
  dispatch switch. It is the closest isolable "entropy-only" cost.
* In `native.json`, `symbols` = context-coded and terminate bins (kind 0) and `raw_bits` =
  bypass bins. `decode_msym_per_s` counts all bins.
* Timings in the development run were taken while other agents were building; use the numbers
  from a fresh serial `run_native.sh`.
