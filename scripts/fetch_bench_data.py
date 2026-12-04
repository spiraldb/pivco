# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

# /// script
# requires-python = ">=3.10"
# dependencies = ["pyarrow==22.0.0", "numpy==2.3.5"]
# ///

"""Download the real-data benchmark inputs that `pivco-bench/` reads.

Run with `scripts/fetch-bench-data.sh`, which provides `pyarrow` and `numpy`. Writes into
`$PIVCO_BENCH_DATA` (default `.bench-data/` at the repository root):

- `pivco-huffman/`: the C reference implementation at the commit `pivco` follows, with its FSE
  submodule. `pivco-bench/build.rs` builds it.
- `bytes/`: byte streams for the byte container. The 11 files the C repository ships in
  `extras/datasets/`, 11 Silesia files, 5 ClickBench string columns, and the ClickBench integer
  columns whose range after frame-of-reference fits a byte, as `u8`.
- `ints/`: ClickBench integer columns as little-endian `u64` after frame-of-reference, and
  dictionary codes of two string columns.

Every input is real data. Each download is checked against a pinned SHA-256, and a step whose
output already exists is skipped, so a rerun only fetches what is missing.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

PIVCO_HUFFMAN_URL = "https://github.com/MarcinZukowski/pivco-huffman.git"
# The commit `pivco` is based on; keep in step with the comparison in README.md.
PIVCO_HUFFMAN_COMMIT = "16b48fcfcbd5cd71d945eb48e2702eec398bb36b"

SILESIA_URL = (
    "https://raw.githubusercontent.com/MiloszKrajewski/SilesiaCorpus/master/{}.zip"
)
# Silesia files that each add a distinct shape. Left out: `osdb`, which a database benchmark
# generates; `reymont` and `webster`, prose like `dickens`; and `ooffice`, an executable like
# `mozilla`.
SILESIA = {
    "dickens": "b0fcae3adb0334b5b3b73b1d1d06edfc5839c0bb7561255e0c490ab4682b46cc",
    "mozilla": "3abdbd504073eda475f5d3d3ee7a69460db465065c329c73dd37ba3a082b8088",
    "mr": "bfb3e0735c7d275d22b3bc5d142e3f5431aacb7d3f7d329c6c9fe51dc1dfea2e",
    "nci": "2982cb2a3fd9360735c74997b2e60f63b2f0a6a3941167cb0021f45dc0225a02",
    "samba": "285c06096c0e24b71e28705f489932482b23d823b306dddc1cd8d0a8145121a1",
    "sao": "eeb657d7511dbdff833853157249506b61cde55a3223f2013e88cbbdb934c36f",
    "x-ray": "f3d111158444a6cb42e7e60a46582755083c58f1657a55613f0edd64c5626ec6",
    "xml": "feeac237babe74e77ca1b7cd72d651ab0a722218ee3d2c07d519625b1a60fe50",
}

HITS_URL = (
    "https://clickhouse-public-datasets.s3.amazonaws.com/"
    "hits_compatible/athena_partitioned/hits_0.parquet"
)
HITS_SHA256 = "fa134fe101e68324e0de851146fda69624f5cbb707d387141d1c2a88a219a16d"
# The first row group (450,560 rows) is enough for every case and avoids reading the whole file.
HITS_ROWS = 262_144
# `Referer` is left out: it has the same shape as `URL`.
HITS_STRINGS = ["URL", "Title", "SearchPhrase", "MobilePhoneModel"]
# Range after frame-of-reference fits a byte: these also go to `bytes/` as `u8`, so the C byte
# codec can decode them: a skewed flag, a binary column, a near-constant sorted column
# (`CounterID`), two mid-size skewed enums and a near-full byte alphabet (`Robotness`). More small
# enums (`Age`, `UserAgent`, ...) would repeat the shape of `OS`.
HITS_BYTE_INTS = [
    "AdvEngineID",
    "CounterID",
    "IsRefresh",
    "OS",
    "Robotness",
    "SearchEngineID",
]
# Wider ranges, `pivco` only: rare large values (`ResolutionWidth`), a region id with a long tail,
# high-cardinality screen widths, and sorted second-of-day timestamps.
HITS_WIDE_INTS = ["EventTime", "RegionID", "ResolutionWidth", "WindowClientWidth"]
# String columns as first-occurrence dictionary codes, the way a dictionary encoder emits them.
HITS_DICT = ["MobilePhoneModel", "SearchPhrase"]

# Reference datasets left out: `pride.txt` is English prose like Silesia's `dickens`.
REFERENCE_SKIP = {"README.md", "pride.txt"}

# Cap on what is stored per byte stream. The benchmarks cut inputs further at run time.
MAX_FILE_BYTES = 8 << 20


def log(msg: str) -> None:
    print(f"fetch-bench-data: {msg}", file=sys.stderr, flush=True)


def download(url: str, sha256: str) -> bytes:
    log(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=600) as resp:
        data = resp.read()
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise SystemExit(f"{url}: expected sha256 {sha256}, got {got}")
    return data


def write(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def git(*args: str, cwd: Path | None = None) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True)


def fetch_pivco_huffman(root: Path) -> Path:
    src = root / "pivco-huffman"
    marker = src / ".fetched"
    if marker.exists() and marker.read_text().strip() == PIVCO_HUFFMAN_COMMIT:
        return src
    if src.exists():
        shutil.rmtree(src)
    log(f"cloning pivco-huffman at {PIVCO_HUFFMAN_COMMIT[:7]}")
    src.mkdir(parents=True)
    git("init", "-q", cwd=src)
    git("remote", "add", "origin", PIVCO_HUFFMAN_URL, cwd=src)
    git("fetch", "-q", "--depth", "1", "origin", PIVCO_HUFFMAN_COMMIT, cwd=src)
    git("checkout", "-q", "FETCH_HEAD", cwd=src)
    git("submodule", "update", "-q", "--init", "--depth", "1", cwd=src)
    marker.write_text(PIVCO_HUFFMAN_COMMIT + "\n")
    return src


def fetch_reference_datasets(src: Path, out: Path) -> None:
    for f in sorted((src / "extras" / "datasets").iterdir()):
        if f.name in REFERENCE_SKIP:
            continue
        dst = out / f"ref.{f.name}"
        if not dst.exists():
            write(dst, f.read_bytes()[:MAX_FILE_BYTES])


def fetch_silesia(out: Path) -> None:
    for name, sha in SILESIA.items():
        dst = out / f"silesia.{name}"
        if dst.exists():
            continue
        with zipfile.ZipFile(io.BytesIO(download(SILESIA_URL.format(name), sha))) as z:
            (member,) = z.namelist()
            write(dst, z.read(member)[:MAX_FILE_BYTES])


def frame_of_reference(column) -> np.ndarray:
    a = column.to_numpy(zero_copy_only=False).astype(np.int64)
    return (a - a.min()).astype(np.uint64)


def dictionary_codes(column) -> np.ndarray:
    _, first, inverse = np.unique(
        np.asarray(column.to_pylist(), dtype=object),
        return_index=True,
        return_inverse=True,
    )
    # Renumber so that codes follow first occurrence, as a streaming dictionary encoder emits them.
    rank = np.empty(len(first), dtype=np.uint64)
    rank[np.argsort(first)] = np.arange(len(first), dtype=np.uint64)
    return rank[inverse]


def expected_files() -> tuple[set[str], set[str]]:
    byte_files = {f"silesia.{n}" for n in SILESIA}
    byte_files |= {f"hits.{n}" for n in HITS_STRINGS}
    byte_files |= {f"hits.{n}.u8" for n in HITS_BYTE_INTS}
    int_files = {f"hits.{n}.u64" for n in HITS_BYTE_INTS + HITS_WIDE_INTS}
    int_files |= {f"hits.{n}.dict.u64" for n in HITS_DICT}
    return byte_files, int_files


def prune(bytes_out: Path, ints_out: Path) -> None:
    """Remove inputs an older version of this script fetched, so the benchmarks skip them."""
    byte_files, int_files = expected_files()
    for f in bytes_out.iterdir():
        if f.name.startswith("ref."):
            if f.name.removeprefix("ref.") in REFERENCE_SKIP:
                f.unlink()
        elif f.name not in byte_files:
            f.unlink()
    for f in ints_out.iterdir():
        if f.name not in int_files:
            f.unlink()


def fetch_hits(root: Path, bytes_out: Path, ints_out: Path) -> None:
    byte_files, int_files = expected_files()
    hits_bytes = {f for f in byte_files if f.startswith("hits.")}
    if all((bytes_out / f).exists() for f in hits_bytes) and all(
        (ints_out / f).exists() for f in int_files
    ):
        return
    parquet = root / "hits_0.parquet"
    if not parquet.exists():
        write(parquet, download(HITS_URL, HITS_SHA256))
    table = pq.ParquetFile(parquet).read_row_group(0).slice(0, HITS_ROWS)
    for name in HITS_STRINGS:
        values = [
            v if isinstance(v, bytes) else v.encode()
            for v in table.column(name).to_pylist()
        ]
        write(bytes_out / f"hits.{name}", b"\n".join(values)[:MAX_FILE_BYTES])
    for name in HITS_BYTE_INTS + HITS_WIDE_INTS:
        values = frame_of_reference(table.column(name))
        write(ints_out / f"hits.{name}.u64", values.astype("<u8").tobytes())
        if name in HITS_BYTE_INTS:
            if values.max() > 255:
                raise SystemExit(
                    f"hits.{name} does not fit a byte after frame-of-reference"
                )
            write(bytes_out / f"hits.{name}.u8", values.astype(np.uint8).tobytes())
    for name in HITS_DICT:
        codes = dictionary_codes(table.column(name))
        write(ints_out / f"hits.{name}.dict.u64", codes.astype("<u8").tobytes())
    parquet.unlink()


def main() -> None:
    default = Path(__file__).resolve().parent.parent / ".bench-data"
    root = Path(os.environ.get("PIVCO_BENCH_DATA") or default)
    bytes_out = root / "bytes"
    ints_out = root / "ints"
    bytes_out.mkdir(parents=True, exist_ok=True)
    ints_out.mkdir(parents=True, exist_ok=True)
    src = fetch_pivco_huffman(root)
    fetch_reference_datasets(src, bytes_out)
    fetch_silesia(bytes_out)
    fetch_hits(root, bytes_out, ints_out)
    prune(bytes_out, ints_out)
    log(f"done: {root}")


if __name__ == "__main__":
    main()
