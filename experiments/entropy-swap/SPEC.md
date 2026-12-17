# Entropy-coder swap experiment: shared spec

Goal: for each format (H.264, MP4, AV1, JPEG XL, PNG) replace the native entropy coder with
pivco (`/home/user/pivco`, a static order-0 256-symbol wavelet-tree Huffman codec with optional
rANS-compressed skewed bitmaps) and compare size, encode speed and decode speed of the entropy
stage only.

## Method: symbol-stream substitution

1. Instrument the native decoder to record every symbol its entropy decoder returns, with the
   context (or CDF / distribution / table) it was decoded under, grouped per independently
   decodable unit (slice, tile, group, file).
2. Write those symbols as a stream dump (format below). Symbols coded as raw/bypass/extra bits
   go into `kind=1` raw-bit streams (stored uncompressed by pivco, counted at ceil(bits/8)).
3. A native **replay harness** runs only the native entropy engine (e.g. ffmpeg's get_cabac,
   dav1d msac, jxl-oxide ANS reader) over the original compressed bytes, driving it with the
   recorded context sequence, with no reconstruction. It prints the best-of-N time. It must
   check that the symbols it decodes match the recorded ones.
4. If feasible, a native **encode replay**: re-encode the recorded (context, symbol) sequence
   with the native entropy encoder (e.g. a CABAC encoder, an od_ec encoder) from the same
   initial state. This validates the dump (size should match the native payload within ~1%) and
   gives native entropy encode time.
5. The shared evaluator (`pivco-eval`, written separately) runs pivco on the dumps under several
   stream-splitting strategies and reports size and speeds.

## Stream dump format (`*.pvst`, little-endian)

```
magic  b"PVST0001"            8 bytes
u32    num_units
per unit:
  u32  name_len, name bytes   unit label, e.g. "frame12/slice0" or "tile3"
  u64  native_bytes           size of the native entropy-coded payload for this unit
  u32  num_streams
  per stream:
    u32 name_len, name bytes  context label, e.g. "ctx:105", "cdf:coef_base:q2:tx1:ctx7",
                              "bypass". Use stable names so streams with the same name in
                              different units can be merged.
    u8  kind                  0 = byte symbols to entropy-code, 1 = raw bits
    u64 len                   symbols for kind 0, bits for kind 1
    data                      len bytes for kind 0, ceil(len/8) bytes for kind 1 (LSB-first)
```

Kind-0 symbols must be < 256. Larger alphabets are split hybrid-uint style into a token byte
plus raw extra bits, and the split is stated in the format's notes. Binary decisions (CABAC
bins, AV1 bools) are written as bytes 0/1 in the stream of their context.

Order within a stream is decode order. The replay harness, not the dump, carries the
interleaving across streams.

## Deliverables per format (in `experiments/entropy-swap/<format>/`)

- `README.md`: data sources (URLs), how files were produced, instrumentation points, what is
  counted as the native payload, caveats.
- Scripts to download/encode the data into `/home/user/lab-data/<format>/` (never commit data).
- Instrumentation patch or code, and build script.
- Dumps in `/home/user/lab-data/<format>/dumps/*.pvst`.
- `native.json` written by the replay harness: per file
  `{file, units, native_payload_bytes, symbols, raw_bits, native_entropy_decode_ns,
    native_entropy_encode_ns (or null), full_decode_ns (whole native decoder, for context)}`.
- Times: single thread, best of >= 5 runs, release build, `-O2`/`-O3 -march=native`.

Machine: 4 vCPU Xeon (AVX-512, VBMI2), shared with other agents during development. Final
timings are re-run serially at the end, so harnesses must be re-runnable via one script
(`run_native.sh`).
