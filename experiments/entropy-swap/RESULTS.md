# Swapping the entropy coder of H.264, MP4, AV1, JPEG XL and PNG for pivco

Each format's native entropy decoder was instrumented to record every symbol it returns, with
the context it was decoded in. The native engine was then timed alone by replaying that sequence
over the original bitstream (no reconstruction), and the same symbols were re-coded with pivco.
Every leg is validated: the decode replays match the recorded symbols, and native encode replays
reproduce the original payload exactly (CABAC, od_ec, JXL ANS, AAC Huffman). See `SPEC.md` and
each format's `README.md`.

Machine: 4 vCPU Xeon @ 2.1 GHz (AVX-512), single thread, best of 7–9, all runs serial on an idle
machine (`run_all.sh`, aggregated by `report.py`). Sizes count pivco's trees, node headers and
bodies, raw (bypass/extra) bits and per-stream lengths, but not the 24-byte standalone container
header.

## Headline (best-size configuration per format)

| Format | Native entropy coder | Size vs native | Entropy decode speedup | Entropy encode speedup |
|---|---|---:|---:|---:|
| H.264 | CABAC (FFmpeg asm) | 1.054x | 45x | 5.4x |
| H.264, coefficient levels as symbols | CABAC | 1.131x | 49x (55x PH) | 6.5x |
| MP4 audio | AAC Huffman (FFmpeg) | 0.987x | 54x | 2.4x |
| AV1 | msac (dav1d asm) | 1.086x | 47x | 5.2x |
| JPEG XL | ANS (jxl-oxide) | 1.071x | 36x | 5.8x |
| JPEG XL, pivco's own context clustering (k=64) | ANS | 1.070x | 65x | 9.4x |
| PNG | DEFLATE Huffman (libdeflate) | 1.002x | ~9x entropy stage, 1.47x end to end | 120x vs libdeflate -9 (LZ reused) |

These use streams pooled per file. With streams pooled over a GOP (30 frames/tiles), sizes are
1.087x (H.264), 1.17x (AV1), and decode speedups drop to 20–27x, because pivco's per-stream fixed
cost (tree, headers, per-call setup) is paid hundreds of times per GOP.

## What made the sizes work (the "magic")

1. **Stream per context.** One undifferentiated stream is 1.2x (PNG) to 2x (AV1) larger.
2. **Per-stream symbol extension.** Binary and 2–16-symbol alphabets are packed 8/4/2 per byte
   when that is smaller (`PIVCO_PACK_AUTO`). Huffman cannot spend under 1 bit per symbol, and this
   both saves size (H.264 1.10x → 1.05x) and multiplies symbols per decoded byte.
3. **Pooling over many units.** Per-frame streams are 1.6x for H.264; per GOP 1.09x; per file
   1.05x.
4. **Keep LZ77** for PNG (no LZ: 1.17–1.29x).
5. Tuning pivco (block size, segments, joint/exact trees) did not help.

The remaining size gap is mostly adaptivity: CABAC, msac and (less so) JXL adapt probabilities
per context, and a static per-stream coder cannot match that. The ideal static order-0 bound on
the same splits is already 1.04–1.08x of native.

## Caveats

- Native decode replays include a per-op dispatch the real decoders lack, and both sides skip
  the parser's context selection. pivco's raw/bypass bits are stored, not decoded, so the pivco
  side does no work for them. JPEG XL is measured against jxl-oxide; libjxl is ~2x faster on full
  VarDCT decodes, so expect roughly half the JXL speedup against libjxl.
- The entropy stage is 9–33% of a full native decode, so even infinitely fast entropy decode
  speeds up whole-decoder time by at most 1.1–1.5x.
- PNG decode is dominated by LZ77 copying: pivco decodes the Huffman part at ~22 GB/s, but the
  DEFLATE layer as a whole is 1.4–1.5x libdeflate. The PNG encode comparison reuses the
  original LZ77 parse, so it is not a like-for-like encoder.

## Full tables

### H.264 (CABAC): bins per context

| streams | mode | size vs native | decode speedup | encode speedup | pivco decode Msym/s | native decode Msym/s | entropy share of full native decode |
|---|---|---:|---:|---:|---:|---:|---:|
| ctx/file | ph | 1.064x | 47.0x | 6.35x | 6532 | 139 | 32% |
| ctx/file | pha | 1.054x | 45.4x | 5.37x | 6308 | 139 | 32% |
| ctx/g30 | ph | 1.106x | 20.2x | 3.94x | 2810 | 139 | 32% |
| ctx/g30 | pha | 1.087x | 20.1x | 3.51x | 2787 | 139 | 32% |

Per file (ctx/file, pha): size / decode speedup / encode speedup

- `bbb_720_10s`: 1.056x / 42.4x / 5.83x
- `crowd_1080p_crf23`: 1.046x / 37.5x / 4.85x
- `ducks_720p_crf23`: 1.048x / 41.7x / 4.94x
- `foreman_cif_crf16`: 1.068x / 36.3x / 4.42x
- `foreman_cif_crf23`: 1.091x / 20.6x / 3.25x
- `sintel_trailer_720p`: 1.047x / 66.2x / 5.54x

### H.264 (CABAC): levels as symbols

| streams | mode | size vs native | decode speedup | encode speedup | pivco decode Msym/s | native decode Msym/s | entropy share of full native decode |
|---|---|---:|---:|---:|---:|---:|---:|
| ctx/file | ph | 1.160x | 55.4x | 6.56x | 7338 | 132 | 32% |
| ctx/file | pha | 1.131x | 48.9x | 6.49x | 6479 | 132 | 32% |
| ctx/g30 | ph | 1.166x | 44.9x | 6.17x | 5939 | 132 | 32% |
| ctx/g30 | pha | 1.140x | 44.2x | 5.36x | 5849 | 132 | 32% |

Per file (ctx/file, pha): size / decode speedup / encode speedup

- `bbb_720_10s`: 1.129x / 35.2x / 7.22x
- `crowd_1080p_crf23`: 1.096x / 57.6x / 6.19x
- `ducks_720p_crf23`: 1.174x / 79.3x / 6.52x
- `foreman_cif_crf16`: 1.130x / 67.4x / 6.29x
- `foreman_cif_crf23`: 1.134x / 63.3x / 6.36x
- `sintel_trailer_720p`: 1.132x / 70.1x / 5.75x

### MP4 audio (AAC Huffman): codeword per codebook

| streams | mode | size vs native | decode speedup | encode speedup | pivco decode Msym/s | native decode Msym/s | entropy share of full native decode |
|---|---|---:|---:|---:|---:|---:|---:|
| ctx/file | ph | 0.987x | 54.8x | 2.47x | 9692 | 177 | 33% |
| ctx/file | pha | 0.987x | 53.5x | 2.40x | 9459 | 177 | 33% |
| ctx/g47 | ph | 1.076x | 13.3x | 0.81x | 2346 | 177 | 33% |
| ctx/g47 | pha | 1.076x | 12.7x | 0.79x | 2247 | 177 | 33% |

Per file (ctx/file, ph): size / decode speedup / encode speedup

- `sintel_trailer_720p.aac`: 0.987x / 54.8x / 2.47x

### AV1 (msac): symbols per CDF

| streams | mode | size vs native | decode speedup | encode speedup | pivco decode Msym/s | native decode Msym/s | entropy share of full native decode |
|---|---|---:|---:|---:|---:|---:|---:|
| ctx/file | ph | 1.122x | 45.0x | 5.63x | 4398 | 98 | 15% |
| ctx/file | pha | 1.086x | 47.1x | 5.21x | 4603 | 98 | 15% |
| ctx/g30 | ph | 1.201x | 26.8x | 3.30x | 2626 | 98 | 15% |
| ctx/g30 | pha | 1.172x | 27.5x | 2.94x | 2693 | 98 | 15% |

Per file (ctx/file, pha): size / decode speedup / encode speedup

- `FourPeople_720p_svt_p6_crf30`: 1.159x / 31.6x / 2.68x
- `crowd_run_1080p_svt_p6_crf30_2tilecols`: 1.052x / 52.8x / 7.68x
- `ext_av1-1-b8-03-sizeup`: 1.521x / 13.0x / 1.02x
- `ext_bbb_1080_10s_1MB`: 1.115x / 57.1x / 4.67x
- `foreman_cif_100f_aom_cpu4_crf20`: 1.153x / 27.4x / 2.61x
- `foreman_cif_svt_p6_crf30`: 1.126x / 38.2x / 4.10x

### JPEG XL (ANS): tokens per cluster

| streams | mode | size vs native | decode speedup | encode speedup | pivco decode Msym/s | native decode Msym/s | entropy share of full native decode |
|---|---|---:|---:|---:|---:|---:|---:|
| ctx/file | ph | 1.131x | 39.7x | 6.54x | 4601 | 116 | 9% |
| ctx/file | pha | 1.071x | 36.4x | 5.78x | 4211 | 116 | 9% |
| ctx/unit | ph | 1.202x | 21.7x | 3.50x | 2515 | 116 | 9% |
| ctx/unit | pha | 1.151x | 22.8x | 3.26x | 2636 | 116 | 9% |

Per file (ctx/file, pha): size / decode speedup / encode speedup

- `conf_bicycles`: 1.112x / 28.4x / 7.13x
- `conf_cafe`: 1.034x / 50.2x / 10.79x
- `conf_lz77_flower`: 1.043x / 106.9x / 5.46x
- `conf_noise`: 1.036x / 91.0x / 6.85x
- `conf_patches`: 1.196x / 30.9x / 6.24x
- `conf_progressive`: 1.042x / 44.5x / 5.55x
- `conf_upsampling`: 1.152x / 42.0x / 3.57x
- `hopetoun_falls_d1`: 1.030x / 47.7x / 7.06x
- `hopetoun_falls_ll`: 1.096x / 25.9x / 4.76x
- `kodim01_d1`: 1.050x / 48.3x / 5.83x
- `kodim01_ll`: 1.038x / 73.4x / 7.10x
- `kodim03_d1`: 1.058x / 58.0x / 6.22x
- `kodim03_ll`: 1.058x / 57.6x / 8.45x
- `kodim05_d1`: 1.040x / 59.5x / 6.73x
- `kodim05_ll`: 1.038x / 83.2x / 8.70x
- `kodim13_d1`: 1.038x / 72.2x / 8.64x
- `kodim13_ll`: 1.034x / 71.9x / 10.34x
- `kodim20_d1`: 1.072x / 63.5x / 6.73x
- `kodim20_ll`: 1.050x / 71.8x / 7.83x
- `kodim23_d1`: 1.077x / 44.2x / 5.47x
- `kodim23_ll`: 1.051x / 80.0x / 9.73x
- `screenshot_d1`: 1.054x / 64.0x / 6.36x
- `screenshot_ll`: 1.320x / 64.2x / 5.47x

### JPEG XL (ANS): tokens per raw ctx

| streams | mode | size vs native | decode speedup | encode speedup | pivco decode Msym/s | native decode Msym/s | entropy share of full native decode |
|---|---|---:|---:|---:|---:|---:|---:|
| ctx/file | ph | 1.272x | 16.4x | 2.41x | 1898 | 116 | 9% |
| ctx/file | pha | 1.222x | 15.9x | 2.38x | 1836 | 116 | 9% |
| k64/file | ph | 1.150x | 76.9x | 9.64x | 8899 | 116 | 9% |
| k64/file | pha | 1.070x | 65.4x | 9.41x | 7567 | 116 | 9% |

Per file (k64/file, pha): size / decode speedup / encode speedup

- `conf_bicycles`: 1.122x / 28.7x / 6.25x
- `conf_cafe`: 1.153x / 56.9x / 8.84x
- `conf_lz77_flower`: 1.059x / 138.3x / 7.14x
- `conf_noise`: 1.126x / 59.8x / 6.16x
- `conf_patches`: 1.347x / 36.1x / 10.00x
- `conf_progressive`: 1.256x / 41.4x / 6.91x
- `conf_upsampling`: 1.334x / 25.9x / 1.67x
- `hopetoun_falls_d1`: 1.146x / 50.3x / 7.65x
- `hopetoun_falls_ll`: 1.026x / 71.1x / 10.83x
- `kodim01_d1`: 1.109x / 53.3x / 5.66x
- `kodim01_ll`: 1.043x / 82.5x / 11.69x
- `kodim03_d1`: 1.196x / 48.7x / 4.65x
- `kodim03_ll`: 1.062x / 83.4x / 12.50x
- `kodim05_d1`: 1.106x / 56.5x / 6.28x
- `kodim05_ll`: 1.042x / 119.1x / 12.74x
- `kodim13_d1`: 1.084x / 50.6x / 7.35x
- `kodim13_ll`: 1.034x / 87.2x / 12.92x
- `kodim20_d1`: 1.179x / 42.9x / 5.51x
- `kodim20_ll`: 1.045x / 60.6x / 8.67x
- `kodim23_d1`: 1.226x / 37.3x / 4.70x
- `kodim23_ll`: 1.052x / 89.1x / 10.75x
- `screenshot_d1`: 1.247x / 80.0x / 8.48x
- `screenshot_ll`: 1.066x / 112.7x / 7.00x

### PNG (DEFLATE)

| variant | size vs DEFLATE | DEFLATE-layer decode vs libdeflate | pivco entropy decode GB/s | libdeflate GB/s | pivco encode vs libdeflate -9 |
|---|---:|---:|---:|---:|---:|
| chan/blk/ph | 1.035x | 0.92x | 12.4 | 0.91 | 38x |
| chan/blk/pha | 1.033x | 0.87x | 11.9 | 0.91 | 35x |
| chan/file/ph | 1.008x | 0.95x | 24.4 | 0.91 | 125x |
| chan/file/pha | 1.003x | 0.88x | 20.5 | 0.91 | 112x |
| noLZ-planes/ph | 1.287x | 10.70x | 9.8 | 0.91 | 55x |
| noLZ-planes/pha | 1.174x | 7.86x | 7.2 | 0.91 | 48x |
| plain/blk/ph | 1.017x | 1.47x | 17.0 | 0.91 | 50x |
| plain/blk/pha | 1.016x | 1.36x | 16.7 | 0.91 | 53x |
| plain/file/ph | 1.007x | 1.36x | 23.4 | 0.91 | 128x |
| plain/file/pha | 1.002x | 1.47x | 22.0 | 0.91 | 120x |

Estimated libdeflate Huffman share (libdeflate minus pivco-side LZ execution): 7.68 ms of 20.61 ms; pivco entropy 0.85 ms -> 9x on the entropy stage.
