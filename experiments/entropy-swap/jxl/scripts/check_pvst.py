"""Parse .pvst dumps and print per-file totals (units, native bytes, kind-0 symbols, raw bits).

Usage: python check_pvst.py <file.pvst> [...]
"""
import struct
import sys


def read_pvst(path):
    b = open(path, "rb").read()
    assert b[:8] == b"PVST0001", path
    off = 8
    (nu,) = struct.unpack_from("<I", b, off); off += 4
    units = []
    for _ in range(nu):
        (n,) = struct.unpack_from("<I", b, off); off += 4
        name = b[off:off + n].decode(); off += n
        (native,) = struct.unpack_from("<Q", b, off); off += 8
        (ns,) = struct.unpack_from("<I", b, off); off += 4
        streams = []
        for _ in range(ns):
            (n,) = struct.unpack_from("<I", b, off); off += 4
            sname = b[off:off + n].decode(); off += n
            kind = b[off]; off += 1
            (ln,) = struct.unpack_from("<Q", b, off); off += 8
            nbytes = ln if kind == 0 else (ln + 7) // 8
            streams.append((sname, kind, ln, b[off:off + nbytes])); off += nbytes
        units.append((name, native, streams))
    assert off == len(b), (path, off, len(b))
    return units


for p in sys.argv[1:]:
    u = read_pvst(p)
    native = sum(x[1] for x in u)
    syms = sum(s[2] for x in u for s in x[2] if s[1] == 0)
    raw = sum(s[2] for x in u for s in x[2] if s[1] == 1)
    names = {s[0] for x in u for s in x[2]}
    print(f"{p}: units={len(u)} native_bytes={native} symbols={syms} raw_bits={raw} stream_names={len(names)}")
