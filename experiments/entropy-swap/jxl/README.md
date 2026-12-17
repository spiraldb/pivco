# JPEG XL: entropy-coder swap, native side

Native decoder: [jxl-oxide](https://github.com/tirr-c/jxl-oxide) 0.12.6 (Rust); its entropy
decoder is the `jxl-coding` crate (ANS with alias tables or Brotli-style prefix codes, context
map / clustering, hybrid-uint, LZ77). It is instrumented to record every token, and an
uninstrumented build of the same crate replays the recorded streams for timing.

## Layout

| Path | What |
| --- | --- |
| `build.sh` | Clones jxl-oxide 0.12.6 into `/home/user/lab-data/jxl/src/jxl-oxide`, applies `jxl-oxide-record.patch`, builds both binaries (`-j3`) |
| `jxl-oxide-record.patch` | Instrumentation (`git diff` against tag 0.12.6) |
| `recorder/` | `jxl-recorder`: decodes a file single-threaded with recording on and writes the dumps |
| `replay/` | `jxl-replay`: native entropy decode replay, native encode replay, full-decode timing (release, `-C target-cpu=native`, LTO, 1 CGU) |
| `scripts/fetch_and_encode.sh` | Downloads the sources and encodes the test set (calls `encode.py` and `make_screenshot.py`) |
| `scripts/libjxl_decode_time.py` | Single-threaded libjxl 0.13.0 full-decode time, using the libjxl bundled in `imagecodecs` |
| `scripts/check_pvst.py` | Parses `.pvst` files and prints totals |
| `run_native.sh` | One re-runnable entry point: builds, records missing dumps (`RERECORD=1` to redo them), runs the replays serially and writes `native.json` |

Data, builds and dumps live in `/home/user/lab-data/jxl/{data,src,build,dumps}`. Total input is
about 11.5 MB of `.jxl`. The `.rec` replay logs take about 1 GB, about 20 B per token.

## Data

* Kodak 01, 03, 05, 13, 20, 23 (768x512): `https://r0k.us/graphics/kodak/kodak/kodimNN.png`.
* Hopetoun Falls (3072x2048, 6.3 MP, Wikimedia Commons):
  `https://upload.wikimedia.org/wikipedia/commons/3/36/Hopetoun_falls.jpg`. It was decoded to
  RGB first, so this is not JPEG recompression. A second large photo, a 4000 px Fronalpstock
  thumbnail, failed: Commons returned HTTP 400, then rate-limited the requests (429).
* `screenshot.png` (1920x1080): a synthetic IDE screenshot. `make_screenshot.py` draws flat UI
  chrome and anti-aliased DejaVu code text using the jxl-coding source. I could not download a
  real screenshot because Commons was returning 429.
* All of the above were encoded with libjxl 0.13.0, through `imagecodecs.jpegxl_encode`, at
  effort 7:
  * `*_d1.jxl`: `distance=1.0` (VarDCT)
  * `*_ll.jxl`: `lossless=True` (modular)
* Third-party files from the libjxl conformance suite
  (`https://raw.githubusercontent.com/libjxl/conformance/master/testcases/<name>/input.jxl`),
  stored as `conf_*.jxl`:
  * `bicycles`: modular
  * `lz77_flower`: modular with LZ77
  * `patches`: patches, a reference frame and VarDCT
  * `cafe`: container
  * `progressive`: VarDCT with several passes
  * `noise`
  * `upsampling`

The fast-lossless encoder path (effort 1, prefix codes and RLE) is not in the set. The replay
supports it through `as_rle`, but no file exercises it.

## Instrumentation (`jxl-oxide-record.patch`)

The recorder is in `jxl-coding/src/rec.rs`, behind the cargo feature `record`. Without the feature
every hook compiles to nothing. With the feature on, recording still only starts when the binary
calls `rec::start()`. `jxl-recorder` does that unless `JXL_REC=0`.

* **Spec**: one top-level `Decoder::parse`. At entry and exit it records the absolute bit address
  (`Bitstream::rec_cursor`, new) and copies the header bytes. The parsed spec includes:
  * the context map (`clusters`)
  * the cluster count
  * whether the code is ANS or prefix
  * `log_alpha_size`
  * the hybrid-uint configs
  * the LZ77 `min_symbol`, `min_length` and length config
  * the ANS 12-bit distributions, or the prefix code lengths

  A `Decoder::parse` nested inside `read_clusters` (the context map's own entropy code) counts as
  header. A thread-local parse depth stops it being recorded as data. Callers set a role label
  before parsing:
  * `toc`, `icc`, `patch`, `spline`: frame-level sections
  * `matree`, `modular`: the MA tree and the modular data
  * `hforder`, `hf`: VarDCT coefficient orders and HF coefficients
  * `ctxmap`: a top-level `read_clusters`, used for the VarDCT block context map
* **Stream (= one pvst unit)**: one run of reads by one decoder instance. `DecoderInner` now has a
  manual `Clone` that starts a new stream. jxl-oxide clones the parsed decoder for each group or
  section. A stream starts at `begin()`, before the 32-bit ANS initial state, or at the first
  read. It ends after the last read. `finalize()` marks it final.
* **Token hooks**:
  * after every `Coder::read_symbol` in `DecoderInner::read_varint_with_multiplier_clustered`, in
    the LZ77 path (literal, length and distance tokens), and in `DecoderRleMode::read_varint_clustered`
  * extra bits are recorded in `read_uint_prefilled`, which covers the token, the LZ77 length and
    the LZ77 distance
  * call-level records (cluster, distance multiplier, returned value) are written in
    `Decoder::read_varint_with_multiplier_clustered`, which `read_varint` and every clustered fast
    path go through, and in the RLE reader
  * `DecoderWithLz77` and `DecoderNoLz77` are not used by jxl-oxide and are not hooked
* **Raw context** (for `*.ctx.pvst`): callers that only pass a cluster set a thread-local
  context first:
  * modular: `MaTreeLeafClustered` and `SimpleMaTable` now carry the leaf context index. It is set
    in `decode_one`, `decode_table_one`, `decode_gradient_table`, `decode_single_node`, the fast
    lossless RLE path and `FlatMaTree::decode_sample`.
  * VarDCT: `hf_coeff.rs` sets `495*nbc*hfp + ctx` for the non-zero counts and the coefficients.
  * Check: for every token, `clusters[ctx] == cluster` held, with 0 mismatches and 0 tokens of
    unknown context across all files.
* **Implicit tokens**: in modular's "single token + Zero predictor" hyper-fast path, a whole
  channel comes from a single-symbol cluster without reading any bits. These tokens are recorded
  (`rec_implicit`) and counted in `implicit_symbols` (2.94 M in total, from `conf_bicycles` and
  `conf_patches`). They are left out of the `.pvst` dumps and the replay: they are not in the
  native bitstream, because the channel size implies the count.

## Dumps (`/home/user/lab-data/jxl/dumps/`)

* `<file>.pvst`: one unit per stream, named `<role>#<i>/<n>`, where `<role>#<i>` is the i-th spec
  with that role in the file and `<n>` is the stream's index within that spec. The unit's streams:
  * kind 0, `<role>#<i>:cluster:<k>`: hybrid-uint tokens of cluster k. JXL tokens are already
    hybrid-uint split, and with ANS they are below the alphabet size, at most 256. A token of
    255 or more (possible with prefix codes) would be written as 255 plus 16 raw bits in
    `raw:tokesc`. None occurred.
  * kind 0, `<role>#<i>:lz77:len` (token minus `min_symbol`) and `<role>#<i>:lz77:dist`:
    LZ77 length and distance tokens. Symbols copied by LZ77 are not in the dump, because they
    are not coded.
  * kind 1, `raw:extra`: all hybrid-uint extra bits (token, LZ77 length and distance), in decode
    order.

  Names carry the spec label so that only streams decoded with the same histogram get merged.
  Each group with its own MA tree is a separate spec, so `hopetoun_falls_ll` has 5033 stream names.
* `<file>.ctx.pvst`: the same, but one kind-0 stream per raw context: `<role>#<i>:ctx:<c>`.
* `native_bytes` per unit is `ceil((end_bit - start_bit) / 8)` of the stream. It includes the
  32-bit ANS state, the 16-bit renormalisation words and the interleaved extra bits. The headers
  (context map, histograms, hybrid-uint and LZ77 configs) are not part of it. They are reported
  separately as `native_header_bytes`: pivco would replace them with its own trees.
* `<file>.meta.json`: per-spec details (coder, clusters, `log_alpha`, LZ77, configs, header bits)
  and per-unit counts.
* `<file>.rec`: the replay log: header bytes and bit offsets, stream bytes, the call sequence, and
  the tokens with their extra bits.

Payload plus headers come to 11.52 MB against 11.52 MB of input (11,378,145 + 139,826 bytes for
11,521,091 bytes of files). The remainder is the codestream and frame headers, the TOC and
padding.

## Replay (`jxl-replay`, `native.json`)

* **Decode**: each used spec is re-parsed with `Decoder::parse` from its recorded bytes and bit
  offset, and the header bit count is checked. Each stream then runs as follows:
  1. `Bitstream::new` on the recorded bytes, then skip to the bit offset.
  2. `clone()` the spec's decoder, as jxl-oxide does per group.
  3. `begin()` if the original called it.
  4. Replay every recorded call (`read_varint_with_multiplier_clustered`, or the RLE reader) and
     check every value.

  A first pass also checks the end bit position and `finalize()`. The timed number,
  `native_entropy_decode_ns`, is the best of N whole-file passes over all streams, with header
  parsing excluded. Header parsing is in `native_header_decode_ns`. `decode_mtokens_per_s` counts
  tokens (including LZ77 length and distance tokens) per second.
* **Encode**: `native_entropy_encode_ns`. JXL ANS works like this:
  * an alias-table reverse map, rebuilt from the recorded 12-bit distributions with the same
    construction as jxl-oxide and libjxl
  * the state is encoded in reverse, starting from `0x130000`, and emits 16 bits when
    `(state >> 20) >= freq`
  * the output is written forward: the 32-bit state, then for each token an optional 16-bit word
    and its extra bits

  Prefix streams use canonical Brotli codes, bit-reversed. The output is compared bit for bit
  with the original stream: every unit of every file is bit-exact (`encode_replay_bitexact_units`
  equals `units`). This validates the dumps. The encoder is my straightforward port, with a
  division per token as in libjxl's `ANSCoder`. It is not tuned.
* **Full decode**:
  * `full_decode_ns`: jxl-oxide, `JxlThreadPool::none()`, load plus render of every keyframe.
  * `libjxl_full_decode_ns`: libjxl 0.13.0 through `imagecodecs.jpegxl_decode(numthreads=1)`,
    called from Python, so it includes the conversion to a numpy array.

## Results (development run; machine shared with other agents, re-run `run_native.sh` for final numbers)

`RUNS=9` (entropy replay) and `FULL_RUNS=5` (full decodes), best of N. 0 replay mismatches in every
file, and the encode replay was bit-exact in every unit.

| file | payload B | header B | tokens | extra bits | ANS dec ms | Mtok/s | enc ms | jxl-oxide full ms | libjxl full ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| conf_bicycles | 72646 | 804 | 849509 | 59081 | 4.83 | 175.7 | 11.69 | 42.1 | 42.8 |
| conf_cafe | 378009 | 3121 | 1100501 | 200762 | 9.78 | 112.5 | 18.03 | 65.4 | 30.2 |
| conf_lz77_flower | 100524 | 2999 | 223031 | 116149 | 4.67 | 47.7 | 4.20 | 53.1 | 59.5 |
| conf_noise | 116649 | 1426 | 341723 | 39819 | 2.78 | 123.0 | 4.69 | 28.2 | 12.3 |
| conf_patches | 62636 | 3162 | 452319 | 115849 | 2.98 | 151.9 | 11.37 | 110.8 | 83.8 |
| conf_progressive | 461412 | 5787 | 3002678 | 324372 | 21.67 | 138.5 | 36.82 | 1189.9 | 453.8 |
| conf_upsampling | 9943 | 606 | 47617 | 7053 | 0.28 | 170.0 | 0.43 | 68.0 | 6.2 |
| hopetoun_falls_d1 | 1357752 | 7631 | 4722825 | 663071 | 40.69 | 116.1 | 70.89 | 338.8 | 171.1 |
| hopetoun_falls_ll | 5488045 | 75355 | 19018031 | 2277390 | 160.85 | 118.2 | 324.38 | 1295.5 | 1375.2 |
| kodim01_d1 | 124491 | 2025 | 382746 | 51113 | 2.92 | 131.0 | 5.49 | 23.0 | 11.1 |
| kodim01_ll | 458107 | 2393 | 1184103 | 316768 | 11.90 | 99.5 | 23.40 | 97.9 | 102.8 |
| kodim03_d1 | 60779 | 1332 | 245186 | 24194 | 1.77 | 138.3 | 3.22 | 22.2 | 9.2 |
| kodim03_ll | 329874 | 2419 | 1184442 | 67866 | 10.23 | 115.8 | 23.02 | 94.7 | 111.3 |
| kodim05_d1 | 130830 | 1889 | 377763 | 67407 | 3.16 | 119.4 | 5.81 | 23.6 | 12.7 |
| kodim05_ll | 489340 | 2742 | 1184791 | 294451 | 11.93 | 99.3 | 24.77 | 81.5 | 125.9 |
| kodim13_d1 | 146582 | 1709 | 411626 | 57143 | 3.38 | 121.9 | 6.04 | 22.6 | 13.9 |
| kodim13_ll | 548585 | 2729 | 1183503 | 507664 | 10.72 | 110.4 | 25.63 | 95.5 | 119.7 |
| kodim20_d1 | 60450 | 1450 | 227875 | 26560 | 1.52 | 150.3 | 2.57 | 20.6 | 10.3 |
| kodim20_ll | 334083 | 2457 | 1053734 | 156883 | 9.09 | 116.0 | 18.84 | 77.6 | 77.9 |
| kodim23_d1 | 55309 | 1387 | 265302 | 21665 | 1.84 | 144.2 | 3.48 | 20.2 | 9.1 |
| kodim23_ll | 372265 | 2266 | 1183742 | 52917 | 10.13 | 116.9 | 23.38 | 97.1 | 105.1 |
| screenshot_d1 | 136672 | 2826 | 540869 | 128289 | 4.47 | 120.9 | 6.69 | 101.1 | 42.3 |
| screenshot_ll | 83162 | 11311 | 3048375 | 256314 | 22.57 | 135.1 | 33.23 | 130.6 | 109.4 |

Almost all of the payload is ANS. Prefix codes appear only in tiny streams:
* `icc` (345–498 B)
* `ctxmap` (7–32 B)
* a few small `matree` streams (≤ 52 B)
* one `toc` stream (2 B)

`hf` dominates VarDCT files, and `modular` dominates lossless and conformance-modular files.

## Caveats

* **Entropy replay cost.** It includes jxl-oxide's per-call overhead:
  * the `Result` wrapping
  * the hybrid-uint decode
  * the LZ77 window bookkeeping when LZ77 is enabled; `lz77_flower` has 624 k calls for 223 k
    tokens, because LZ77 copies are calls that read no token
  * a value compare per call

  The token rate is therefore a native "entropy stage" rate (about 100–175 Mtok/s, roughly
  6–10 ns per token), not a bare ANS-symbol rate.
* **jxl-oxide vs libjxl.** libjxl is about 2x faster on full decodes of VarDCT files, and about
  equal on lossless. libjxl's entropy decoder (`ANSSymbolReader`) was not instrumented. Its
  per-token speed may differ from jxl-oxide's.
* **`.rec` buffer copies.** The `.rec` stream bytes are copied out of jxl-oxide's buffers when a
  stream ends, or when the next stream starts. The replay's exact value and bit-position checks
  confirm the copies are complete.
* **Duplicate streams.** `conf_upsampling` has 2 duplicate streams (same address, length and call
  count, re-read by jxl-oxide), which were dropped.
* **Patch reference frames.** For `conf_patches`, the reference frame that the patches copy from
  is decoded as part of rendering, so it is included in the dump.
* **Machine sharing.** The timings above were taken while the machine was shared with the H.264
  and AV1 agents. `run_native.sh` re-runs everything serially; set `RUNS` and `FULL_RUNS` to
  change N.
