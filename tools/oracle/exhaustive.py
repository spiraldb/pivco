#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
"""Certify the byte minimum over the observed alphabet of one small column."""

import argparse
import tempfile
from itertools import islice
from pathlib import Path

import neighbors
import oracle
import regions


def enumerate_sizes(values, score):
    trees = regions.exhaustive(sorted(values))
    sizes = {}
    while chunk := list(islice(trees, 512)):
        batch = score(chunk)
        if batch.keys() != set(chunk):
            raise ValueError("incomplete exhaustive batch")
        sizes.update(batch)
    return sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--block", type=int, default=16384)
    parser.add_argument("--mode", choices=["ph", "pha"], default="pha")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    if not 1 <= args.block <= 32768:
        parser.error("block size must be in 1..32768")
    data = args.input.read_bytes()
    values = set(data)
    if not 1 <= len(values) <= regions.MAX_EXACT:
        parser.error("expected one to six active symbols")
    worker = oracle.build()
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "column"
        source.write_bytes(data)
        settings = dict(file=source, block=args.block, mode=args.mode)

        def sizes(wires):
            return {
                w: size
                for w, (size, _) in oracle.screen(worker, settings, data, wires).items()
            }

        exact = enumerate_sizes(values, sizes)
        best = min(exact, key=exact.get)
        checked = oracle.measure(worker, settings, {best: "minimum"}, 4)
        if next((r["bytes"] for r in checked if r["tree"] == best), None) != exact[best]:
            raise ValueError("exhaustive winner changed size on replay")
    oracle.write_new(
        args.out,
        dict(
            name=args.input.name,
            sha256=oracle.digest(data),
            system=oracle.identity(worker),
            scripts={
                p.name: oracle.digest(p.read_bytes())
                for p in map(Path, (__file__, regions.__file__, neighbors.__file__))
            },
            block=args.block,
            mode=args.mode,
            sizes=exact,
        ),
    )
    print(len(exact), "trees, minimum", exact[best], "bytes", best)


if __name__ == "__main__":
    main()
