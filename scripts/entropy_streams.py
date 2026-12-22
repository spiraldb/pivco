# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

"""Prepare entropy inputs once, outside the codec timings."""

import ctypes as ct
import hashlib
import io
import os
import re
import struct
import subprocess
import tarfile
import tempfile
import zlib
from bisect import bisect_right
from pathlib import Path

# SHA-256 of each entropy input before any benchmark length cap.
DIGESTS = {
    "jpeg.ac": "68c20cb816142139359982a13ac2877e6f51f43cf9d91f7d6ab76f7b26f25718",
    "jpeg.dc": "0625c84af07b4fa87e5fde97e0a117c0d70821ca2b4045f079aaf4d96927166b",
    "png.logos": "0df7e7f28de556c39eac748d0989df3ea793fb6d8c53874553a1bc5c54c0fd73",
    "png.terminal": "a0f0404479845de99d14bec0fede879b8123afc0efe5d0aa83494af9270d52cf",
    "zstd.dickens.literals": "7713a04102d944d29c13fcf0a6314ba2db624ae100a107998cda8501886a12f5",
    "zstd.dickens.ll": "9a227083ef6f07c0afdde2e8fbf95e98475df9d1f5fef030e8634a4d40d5ee22",
    "zstd.dickens.ml": "3d45175ea745a8b4479958a13590b8e7228574dc1687552d741d8cf8fb08f236",
    "zstd.dickens.of": "b7579718b1055ab4606c1e7093a2b4843bfc86b5c00dc758c38e8460932f3fab",
    "zstd.mozilla.literals": "e9cfdb48dfe1c4ff75bd1615acdbea444841a9e4ee492190b43cde97cbcd3290",
    "zstd.mozilla.ll": "801239f889b1db11121b6f741db7f5c1f09198396ec72a8a38b5dd1a674a353c",
    "zstd.mozilla.ml": "04900bf656b8d333f33606b7acba7908494e2cd96f36cb05ef8b587313db4630",
    "zstd.mozilla.of": "3b259993fc39f94bdd4dba49e33b092dbdc07350a2d15f523b9a4c66cc955046",
    "zstd.xml.literals": "f3da42d239086d36ab260e4c3588984d9748aec96932f18b5522afe2a265f482",
    "zstd.xml.ll": "61184cdb68c0457945bab20d583f1cecb519f114e5d246eda1dfcf5d0c398953",
    "zstd.xml.ml": "696ee86d4e8cd106647781567592b56528be9fd1b4f90ba3ab00595a1e8ad03a",
    "zstd.xml.of": "b301a2ec6eca8e65937e8d1de27f36554b3e77974976a7489aa90cab2f1e2cbe",
}


def jpeg(data):
    """Extract the *actual* Huffman symbols from the reference baseline cat JPEG.

    This intentionally accepts only the layout of this fixture: 4:4:4, one
    interleaved scan, one restart interval per MCU row. Skip amplitude bits.
    """
    assert data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9"
    p = 2
    tables = {}
    while True:
        assert data[p] == 255
        marker = data[p + 1]
        end = p + 2 + int.from_bytes(data[p + 2 : p + 4], "big")
        body = data[p + 4 : end]
        p = end
        if marker == 0xC0:
            assert body == bytes.fromhex("08 063e 0640 03 011100 021101 031101")
        elif marker == 0xDD:
            assert body == b"\x00\xc8"
        elif marker == 0xC4:
            while body:
                table = tables[body[0]] = {}
                code = 0
                sizes, body = body[1:17], body[17:]
                for width, count in enumerate(sizes, 1):
                    for symbol in body[:count]:
                        table[format(code, f"0{width}b")] = symbol
                        code += 1
                    code <<= 1
                    body = body[count:]
        elif marker == 0xDA:
            assert body == bytes.fromhex("03 0100 0211 0311 003f00")
            break

    rows = re.split(b"\xff[\xd0-\xd7]", data[p:-2])
    assert len(rows) == 200
    dc, ac = bytearray(), bytearray()

    def read(table):
        nonlocal pos
        for width in range(1, 17):
            key = bits[pos : pos + width]
            if key in table:
                pos += width
                return table[key]
        raise ValueError("invalid JPEG Huffman code")

    for row in rows:
        bits = "".join(f"{b:08b}" for b in row.replace(b"\xff\x00", b"\xff"))
        pos = 0
        for _ in range(200):
            for lane in (0, 1, 1):
                category = read(tables[lane])
                dc.append(category)
                pos += category
                k = 1
                while k < 64:
                    rs = read(tables[16 + lane])
                    ac.append(rs)
                    if rs == 0:  # end of block
                        break
                    assert rs == 240 or rs & 15
                    k += (rs >> 4) + 1  # ZRL advances by 16
                    pos += rs & 15
                assert k <= 64
        assert 0 <= len(bits) - pos < 8 and all(b == "1" for b in bits[pos:])
    assert len(dc) == 120000
    return {"dc": dc, "ac": ac}


def png(data):
    """Filtered RGBA residual bytes, excluding one filter selector per row."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    p = 8
    compressed = bytearray()
    while p < len(data):
        n, tag = struct.unpack_from(">I4s", data, p)
        body = data[p + 8 : p + 8 + n]
        assert zlib.crc32(tag + body) == struct.unpack_from(">I", data, p + 8 + n)[0]
        if tag == b"IHDR":
            w, h = struct.unpack_from(">II", body)
            assert body[8:] == bytes([8, 6, 0, 0, 0])
        if tag == b"IDAT":
            compressed.extend(body)
        p += n + 12
    rows = zlib.decompress(compressed)
    stride = 4 * w + 1
    assert len(rows) == h * stride and max(rows[::stride]) <= 4
    return b"".join(rows[i + 1 : i + stride] for i in range(0, len(rows), stride))


def zstd(lib, data):
    """Level 3 LZ parse. Convert sequences to entropy alphabets, omitting extra bits."""
    size, ptr = ct.c_size_t, ct.c_void_p
    seq = ct.c_uint * 4  # ZSTD_Sequence: offset, litLength, matchLength, rep
    lib.ZSTD_createCCtx.restype = ptr
    lib.ZSTD_freeCCtx.argtypes = [ptr]
    lib.ZSTD_sequenceBound.argtypes = [size]
    lib.ZSTD_sequenceBound.restype = size
    lib.ZSTD_generateSequences.argtypes = [ptr, ptr, size, ptr, size]
    lib.ZSTD_generateSequences.restype = size
    assert lib.ZSTD_versionNumber() == 10600, "use libzstd 1.6.0"
    buf = (seq * lib.ZSTD_sequenceBound(len(data)))()
    ctx = lib.ZSTD_createCCtx()
    assert ctx
    try:
        count = lib.ZSTD_generateSequences(ctx, buf, len(buf), data, len(data))
        assert 0 < count <= len(buf)
    finally:
        lib.ZSTD_freeCCtx(ctx)
    # RFC 8878 section 3.1.1.3.2.1, lower bounds for length codes.
    ll = [*range(16), 16, 18, 20, 22, 24, 28, 32, 40, 48, *(2**i for i in range(6, 17))]
    ml = [
        *range(3, 35),
        35,
        37,
        39,
        41,
        43,
        47,
        51,
        59,
        67,
        83,
        99,
        *(3 + 2**i for i in range(7, 17)),
    ]
    streams = {k: bytearray() for k in ("literals", "ll", "ml", "of")}
    p = 0
    for i in range(count):
        offset, length, match, rep = buf[i]
        streams["literals"].extend(data[p : p + length])
        p += length
        if not match:  # trailing literals or end-of-block marker
            assert offset == 0
            continue
        assert match >= 3 and 0 < offset <= p and rep <= 3
        assert data[p - offset : p - offset + match] == data[p : p + match]
        streams["ll"].append(bisect_right(ll, length) - 1)
        streams["ml"].append(bisect_right(ml, match) - 1)
        streams["of"].append((rep or offset + 3).bit_length() - 1)
        p += match
    assert p == len(data)
    return streams


# Use immutable, checksum-pinned source archives. Neither Cargo's local cache nor
# the host's libzstd version should affect the bytes the benchmarks see.
PNG_FILES = {
    "png.logos": (
        "logos",
        "0.15.1",
        "logos.png",
        "ff472f899b4ec2d99161c51f60ff7075eeb3097069a36050d8037a6325eb8154",
    ),
    "png.terminal": (
        "console_error_panic_hook",
        "0.1.7",
        "with_panic_hook_node.png",
        "a06aeb73f470f66dcdbf7223caeebb85984942f22f1adb2a088cf9668146bbbc",
    ),
}


def crate(download, name, version, digest):
    url = f"https://static.crates.io/crates/{name}/{name}-{version}.crate"
    return tarfile.open(fileobj=io.BytesIO(download(url, digest)), mode="r:gz")


def build_zstd(download, root):
    """Build only the pinned Zstd implementation for the offline LZ parse."""
    version = "2.2.0+zstd.1.6.0"
    digest = "c3f4089cda6dda4dc43c43dd9f8964140064fd2f752f3da46c3a483c3c175160"
    with crate(download, "zstd-sys", version, digest) as archive:
        for member in archive:
            if not member.isfile():
                continue
            rel = member.name.removeprefix(f"zstd-sys-{version}/zstd/lib/")
            if rel == member.name or not rel.endswith((".h", ".c")):
                continue
            path = root / rel
            if not path.resolve().is_relative_to(root):
                raise ValueError(member.name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.extractfile(member).read())
    sources = [
        p
        for d in ("common", "compress", "decompress")
        for p in sorted((root / d).glob("*.c"))
    ]
    lib = root / "libzstd.so"
    subprocess.run(
        [
            os.environ.get("CC", "cc"),
            "-O1",
            "-shared",
            "-fPIC",
            "-DZSTD_DISABLE_ASM",
            *sources,
            "-o",
            lib,
        ],
        cwd=root,
        check=True,
    )
    return ct.CDLL(str(lib))


def fetch(out, download, write):
    """Prepare only missing or stale streams and check them before publishing."""

    def valid(name, data):
        return hashlib.sha256(data).hexdigest() == DIGESTS[name]

    def save(name, data):
        if not valid(name, data):
            raise ValueError(f"Unexpected entropy stream checksum for {name}")
        write(out / name, data)

    missing = {
        name
        for name in DIGESTS
        if not (out / name).is_file() or not valid(name, (out / name).read_bytes())
    }
    if missing.intersection({"jpeg.ac", "jpeg.dc"}):
        for key, data in jpeg((out / "ref.cat-image.jpg").read_bytes()).items():
            save(f"jpeg.{key}", data)

    for key in missing.intersection(PNG_FILES):
        name, version, filename, digest = PNG_FILES[key]
        with crate(download, name, version, digest) as archive:
            data = archive.extractfile(f"{name}-{version}/{filename}").read()
            save(key, png(data))

    corpora = {name.split(".")[1] for name in missing if name.startswith("zstd.")}
    if corpora:
        with tempfile.TemporaryDirectory() as tmp:
            lib = build_zstd(download, Path(tmp).resolve())
            for corpus in sorted(corpora):
                for key, data in zstd(
                    lib, (out / f"silesia.{corpus}").read_bytes()
                ).items():
                    save(f"zstd.{corpus}.{key}", data)
