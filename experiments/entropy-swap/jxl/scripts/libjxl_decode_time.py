"""Best-of-N single-threaded libjxl (0.13.0, bundled in imagecodecs) full decode time.

Usage: python libjxl_decode_time.py <runs> <file.jxl> [...]  -> JSON lines {file, libjxl_full_decode_ns}
"""
import json
import os
import sys
import time

import imagecodecs

runs = int(sys.argv[1])
for p in sys.argv[2:]:
    data = open(p, "rb").read()
    best = None
    for _ in range(runs):
        t = time.perf_counter_ns()
        imagecodecs.jpegxl_decode(data, numthreads=1)
        dt = time.perf_counter_ns() - t
        best = dt if best is None else min(best, dt)
    print(json.dumps({"file": os.path.basename(p), "libjxl_full_decode_ns": best}))
