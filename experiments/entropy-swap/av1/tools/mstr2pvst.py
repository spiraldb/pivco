#!/usr/bin/env python3
"""Convert a dav1d msac trace (*.mstr, see dav1d-patch) into PVST stream dumps.

usage: mstr2pvst.py <cdf_layout.json> <trace.mstr> <out.pvst> <out.ctxgroup.pvst>

Unit = one AV1 tile ("f<frame>/t<row>_<col>"), native_bytes = tile data size.
Streams (kind 0, one byte per symbol, decode order):
  cdf:<CdfContext field>[i][j]..  every adaptive multi-symbol / bool symbol decoded with that CDF
                                  (adapt4/8/16 symbols 0..15, bool_adapt 0/1, hi_tok 3..15 in
                                  its br_tok CDF: one hi_tok call = one symbol)
  bool:partition_gathered_{top,left}  the non-adaptive bools at frame edges whose probability
                                  is gathered from the partition CDF (dav1d_msac_decode_bool)
Streams (kind 1, raw bits, LSB-first in decode order): every equiprobable bool, by call site:
  raw:<what>  (coef sign, golomb, eob extra bits, cdef idx, delta q/lf, loop-restoration
              subexp, palette, ...)
The ctxgroup variant merges all contexts of one CDF field (indices stripped, e.g.
cdf:coef.base_tok, cdf:mv.comp.classes)."""
import bisect, json, struct, sys
import numpy as np

OP = np.dtype([('kind', 'u1'), ('n', 'u1'), ('val', 'u1'), ('file', 'u1'),
               ('line', '<u2'), ('pad', '<u2'), ('off', '<u4')])
K_EQUI, K_BOOL = 5, 6

# dav1d 1.5.5 + msac-trace patch call sites (file 0 = src/decode.c, 1 = src/recon_tmpl.c)
SITES = {
    (0, 387): 'pal.color_idx0_uniform',
    (0, 991): 'cdef_idx', (0, 1016): 'delta_q.nbits', (0, 1017): 'delta_q.bits',
    (0, 1021): 'delta_q.sign', (0, 1037): 'delta_lf.nbits', (0, 1038): 'delta_lf.bits',
    (0, 1042): 'delta_lf.sign', (0, 1651): 'wedge.mask_sign',
    (0, 2372): 'partition_gathered_top', (0, 2400): 'partition_gathered_left',
    (0, 2583): 'lr.wiener_subexp', (0, 2586): 'lr.wiener_subexp', (0, 2589): 'lr.wiener_subexp',
    (0, 2593): 'lr.wiener_subexp', (0, 2596): 'lr.wiener_subexp', (0, 2599): 'lr.wiener_subexp',
    (0, 2609): 'lr.sgrproj_idx', (0, 2612): 'lr.sgrproj_subexp', (0, 2614): 'lr.sgrproj_subexp',
    (1, 53): 'coef.golomb_prefix', (1, 54): 'coef.golomb_suffix',
    (1, 436): 'coef.eob_extra', (1, 642): 'coef.ac_sign', (1, 691): 'coef.ac_sign',
    (1, 2223): 'pal.reuse', (1, 2234): 'pal.y_bits', (1, 2237): 'pal.y_bits',
    (1, 2241): 'pal.y_bits', (1, 2291): 'pal.v_bits', (1, 2292): 'pal.v_bits',
    (1, 2293): 'pal.v_bits', (1, 2296): 'pal.v_bits', (1, 2297): 'pal.v_bits',
    (1, 2302): 'pal.v_bits',
}


def site_name(f, l):
    return SITES.get((f, l), f'site{f}_{l}')


class Layout:
    def __init__(self, path):
        j = json.load(open(path))
        self.fields = sorted(j['fields'], key=lambda f: f['off'])
        self.starts = [f['off'] for f in self.fields]
        self.cache = {}

    def name(self, off):
        r = self.cache.get(off)
        if r:
            return r
        i = bisect.bisect_right(self.starts, off) - 1
        f = self.fields[i]
        dims = f['dims']
        rel = off - f['off']
        row, sub = divmod(rel, dims[-1])
        idx = []
        for d in reversed(dims[:-1]):
            row, k = divmod(row, d)
            idx.append(k)
        if row:
            raise ValueError(f'offset {off} outside field {f["name"]}')
        idx.reverse()
        full = 'cdf:' + f['name'] + ''.join(f'[{k}]' for k in idx) + (f'+{sub}' if sub else '')
        grp = 'cdf:' + ''.join(c for c in _strip_idx(f['name']))
        r = self.cache[off] = (full, grp)
        return r


def _strip_idx(s):
    out, depth = [], 0
    for c in s:
        if c == '[':
            depth += 1
        elif c == ']':
            depth -= 1
        elif not depth:
            out.append(c)
    return ''.join(out)


def read_tiles(path):
    b = memoryview(open(path, 'rb').read())
    assert bytes(b[:8]) == b'MSTR0001'
    p = 8
    while p < len(b):
        magic, seq, frame, row, col, disable, cdf_bytes = struct.unpack_from('<7I', b, p)
        assert magic == 0x454c4954
        p += 28
        sz, = struct.unpack_from('<Q', b, p); p += 8 + sz + cdf_bytes
        n, = struct.unpack_from('<Q', b, p); p += 8
        ops = np.frombuffer(b, OP, n, p); p += n * OP.itemsize
        yield dict(seq=seq, frame=frame, row=row, col=col, sz=sz, ops=ops)


def tile_streams(t, lay, grouped):
    """returns ordered dict name -> (kind, np.uint8 array of symbols or bits)"""
    ops = t['ops']
    out = {}
    kind = ops['kind']
    # key per op: cdf offset for adaptive ops, site for fixed/equi bools
    is_cdf = (kind != K_EQUI) & (kind != K_BOOL)
    key = np.where(is_cdf, ops['off'].astype(np.int64),
                   (1 << 40) + (kind.astype(np.int64) << 32) +
                   (ops['file'].astype(np.int64) << 16) + ops['line'])
    order = np.argsort(key, kind='stable')
    ks = key[order]
    vals = ops['val'][order]
    bounds = np.flatnonzero(np.diff(ks)) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [len(ks)]))
    parts = {}  # name -> (kind, [(first_op_index, array)])
    for s, e in zip(starts, ends):
        k = int(ks[s])
        if k < (1 << 40):
            full, grp = lay.name(k)
            nm, sk = (grp if grouped else full), 0
        else:
            okind = (k >> 32) & 0xff
            f, l = (k >> 16) & 0xff, k & 0xffff
            sk = 1 if okind == K_EQUI else 0
            nm = ('raw:' if sk else 'bool:') + site_name(f, l)
        parts.setdefault(nm, (sk, []))[1].append((order[s:e], vals[s:e]))
    for nm in sorted(parts):
        sk, lst = parts[nm]
        if len(lst) == 1:
            v = lst[0][1]
        else:  # merged streams: restore decode order
            idx = np.concatenate([a for a, _ in lst])
            v = np.concatenate([b for _, b in lst])[np.argsort(idx, kind='stable')]
        out[nm] = (sk, np.ascontiguousarray(v, dtype=np.uint8))
    return out


def write_pvst(path, units):
    with open(path, 'wb') as fo:
        fo.write(b'PVST0001')
        fo.write(struct.pack('<I', len(units)))
        for name, native, streams in units:
            nb = name.encode()
            fo.write(struct.pack('<I', len(nb)) + nb + struct.pack('<QI', native, len(streams)))
            for sn, (sk, arr) in streams.items():
                b = sn.encode()
                fo.write(struct.pack('<I', len(b)) + b + struct.pack('<BQ', sk, len(arr)))
                if sk == 1:
                    fo.write(np.packbits(arr, bitorder='little').tobytes())
                else:
                    assert arr.max(initial=0) < 256
                    fo.write(arr.tobytes())


def main():
    layout, trace, out, outg = sys.argv[1:5]
    lay = Layout(layout)
    u_full, u_grp = [], []
    syms = bits = native = 0
    for t in read_tiles(trace):
        nm = f"f{t['frame']}/t{t['row']}_{t['col']}"
        sf = tile_streams(t, lay, False)
        sg = tile_streams(t, lay, True)
        u_full.append((nm, t['sz'], sf))
        u_grp.append((nm, t['sz'], sg))
        native += t['sz']
        for sk, a in sf.values():
            if sk:
                bits += len(a)
            else:
                syms += len(a)
    write_pvst(out, u_full)
    write_pvst(outg, u_grp)
    print(json.dumps(dict(dump=out, units=len(u_full), native_payload_bytes=native,
                          symbols=syms, raw_bits=bits,
                          streams_full=len({s for _, _, st in u_full for s in st}),
                          streams_ctxgroup=len({s for _, _, st in u_grp for s in st}))))


if __name__ == '__main__':
    main()
