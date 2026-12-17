#!/usr/bin/env python3
"""Aggregate native replay timings and pivco-eval results into per-format tables (markdown)."""
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
R = sys.argv[1] if len(sys.argv) > 1 else "/home/user/lab-data/results"


def load_jsonl(p):
    return [json.loads(line) for line in open(p) if line.strip()]


def stem_of_native(fmt, e):
    f = os.path.basename(e["file"])
    if fmt == "aac":
        return f.split(".")[0] + ".aac"
    return f.rsplit(".", 1)[0]


def stem_of_pvst(path):
    b = os.path.basename(path)[: -len(".pvst")]
    for suf in (".ctx", ".lvl", ".se", ".ctxgroup"):
        if b.endswith(suf):
            return b[: -len(suf)]
    return b


native = {}
for e in json.load(open(f"{HERE}/h264/native.json")):
    fmt = "aac" if e["file"].endswith("#aac") else "h264"
    native[(fmt, stem_of_native(fmt, e))] = dict(
        bytes=e["native_payload_bytes"], dec=e["native_entropy_decode_ns"],
        enc=e.get("native_entropy_encode_ns"), full=e.get("full_decode_ns"))
for e in json.load(open(f"{HERE}/av1/native.json")):
    native[("av1", stem_of_native("av1", e))] = dict(
        bytes=e["native_payload_bytes"], dec=e["native_entropy_decode_ns"],
        enc=e.get("native_entropy_encode_ns"), full=e.get("full_decode_ns"))
for e in json.load(open(f"{HERE}/jxl/native.json")):
    native[("jxl", stem_of_native("jxl", e))] = dict(
        # pivco carries its own trees, so compare against payload + histogram headers.
        bytes=e["native_payload_bytes"] + e["native_header_bytes"],
        dec=e["native_entropy_decode_ns"] + e.get("native_header_decode_ns", 0),
        enc=e.get("native_entropy_encode_ns"), full=e.get("full_decode_ns"))

runs = [
    ("h264", "bins per context", "pivco_h264_ctx.jsonl"),
    ("h264", "levels as symbols", "pivco_h264_lvl.jsonl"),
    ("aac", "codeword per codebook", "pivco_aac.jsonl"),
    ("av1", "symbols per CDF", "pivco_av1.jsonl"),
    ("jxl", "tokens per cluster", "pivco_jxl.jsonl"),
    ("jxl", "tokens per raw ctx", "pivco_jxl_ctx.jsonl"),
]

out = []
names = {"h264": "H.264 (CABAC)", "aac": "MP4 audio (AAC Huffman)", "av1": "AV1 (msac)",
         "jxl": "JPEG XL (ANS)"}
for fmt, label, fn in runs:
    p = f"{R}/{fn}"
    if not os.path.exists(p):
        continue
    rows = load_jsonl(p)
    agg = defaultdict(lambda: defaultdict(float))
    per_file = defaultdict(dict)
    for r in rows:
        st = stem_of_pvst(r["file"])
        n = native.get((fmt, st))
        if n is None:
            print(f"warn: no native for {fmt} {st}", file=sys.stderr)
            continue
        key = (r["strategy"], r["mode"])
        a = agg[key]
        a["nb"] += n["bytes"]
        a["pb"] += r["pivco_bytes_lean"]
        a["nd"] += n["dec"]
        a["pd"] += r["dec_ns"]
        a["pe"] += r["enc_ns"]
        a["ne"] += n["enc"] or 0
        a["sym"] += r["orig_symbols"]
        a["full"] += n["full"] or 0
        per_file[key][st] = (r["pivco_bytes_lean"] / n["bytes"], n["dec"] / r["dec_ns"],
                             (n["enc"] or 0) / r["enc_ns"])
    out.append(f"\n### {names[fmt]}: {label}\n")
    out.append("| streams | mode | size vs native | decode speedup | encode speedup | pivco decode Msym/s | native decode Msym/s | entropy share of full native decode |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for key, a in sorted(agg.items()):
        out.append(
            f"| {key[0]} | {key[1]} | {a['pb']/a['nb']:.3f}x | {a['nd']/a['pd']:.1f}x | "
            f"{a['ne']/a['pe']:.2f}x | {a['sym']/a['pd']*1e3:.0f} | {a['sym']/a['nd']*1e3:.0f} | "
            f"{a['nd']/a['full']*100 if a['full'] else float('nan'):.0f}% |")
    best = min(agg, key=lambda k: agg[k]["pb"] / agg[k]["nb"])
    out.append(f"\nPer file ({best[0]}, {best[1]}): size / decode speedup / encode speedup\n")
    for st, (s, d, e) in sorted(per_file[best].items()):
        out.append(f"- `{st}`: {s:.3f}x / {d:.1f}x / {e:.2f}x")

p = f"{R}/png.jsonl"
if os.path.exists(p):
    rows = load_jsonl(p)
    nat = {r["file"]: r for r in rows if r["variant"] == "native"}
    agg = defaultdict(lambda: defaultdict(float))
    for r in rows:
        if r["variant"] == "native":
            continue
        n = nat[r["file"]]
        a = agg[r["variant"]]
        a["nb"] += r["deflate_bytes"]
        a["pb"] += r["pivco_bytes"]
        a["ld"] += r["libdeflate_dec_ns"]
        a["ent"] += r["entropy_dec_ns"]
        a["e2e"] += r.get("e2e_dec_ns", r["entropy_dec_ns"])
        a["lz"] += r.get("lz_exec_ns") or 0
        a["pe"] += r["enc_ns"]
        a["le"] += n["libdeflate_l9_enc_ns"]
        a["raw"] += r["filtered_bytes"]
    out.append("\n### PNG (DEFLATE)\n")
    out.append("| variant | size vs DEFLATE | DEFLATE-layer decode vs libdeflate | pivco entropy decode GB/s | libdeflate GB/s | pivco encode vs libdeflate -9 |")
    out.append("|---|---:|---:|---:|---:|---:|")
    for v, a in sorted(agg.items()):
        out.append(
            f"| {v} | {a['pb']/a['nb']:.3f}x | {a['ld']/a['e2e']:.2f}x | {a['raw']/a['ent']:.1f} | "
            f"{a['raw']/a['ld']:.2f} | {a['le']/a['pe']:.0f}x |")
    a = agg.get("plain/file/pha")
    if a and a["lz"]:
        est = a["ld"] - a["lz"]
        out.append(f"\nEstimated libdeflate Huffman share (libdeflate minus pivco-side LZ execution): "
                   f"{est/1e6:.2f} ms of {a['ld']/1e6:.2f} ms; pivco entropy {a['ent']/1e6:.2f} ms "
                   f"-> {est/a['ent']:.0f}x on the entropy stage.")

print("\n".join(out))
