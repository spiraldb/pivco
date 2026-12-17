"""Encode every image in <src_dir> with libjxl (via imagecodecs) at d=1 (VarDCT) and lossless.

Usage: python encode.py <src_dir> <out_dir>
"""
import os
import sys

import imagecodecs
import numpy as np
from PIL import Image

src, out = sys.argv[1], sys.argv[2]
for name in sorted(os.listdir(src)):
    if not name.lower().endswith((".png", ".jpg")):
        continue
    stem = os.path.splitext(name)[0]
    img = None
    for tag, kw in (("d1", dict(distance=1.0, effort=7)), ("ll", dict(lossless=True, effort=7))):
        dst = os.path.join(out, f"{stem}_{tag}.jxl")
        if os.path.exists(dst):
            continue
        if img is None:
            img = np.asarray(Image.open(os.path.join(src, name)).convert("RGB"))
        data = imagecodecs.jpegxl_encode(img, numthreads=3, **kw)
        with open(dst, "wb") as f:
            f.write(data)
        print(f"{dst}: {img.shape[1]}x{img.shape[0]} -> {len(data)} bytes")
