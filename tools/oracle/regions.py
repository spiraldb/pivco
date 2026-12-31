# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
"""Rebuild a small connected region without walking through intermediate trees."""

from itertools import permutations

import neighbors as n


def shapes(parts, depth):
    """All ordered binary joins of intact parts, plus legal flat replacements."""
    if len(parts) == 1:
        if n.height(parts[0]) <= depth:
            yield parts[0]
        return
    if depth < 1:
        return
    values = b"".join(map(n.symbols, parts))
    size = len(values)
    if size > 2**depth:
        return
    if size >= 4 and size & (size - 1) == 0:
        yield n.packed(values)
        if size < 256:
            yield n.packed(values, True)
    for i in range(1, len(parts)):
        for a in shapes(parts[:i], depth - 1):
            for b in shapes(parts[i:], depth - 1):
                yield a, b


MAX_EXACT = 6


def exhaustive(values):
    """Enumerate the entire active-alphabet space only for tiny inputs."""
    if not 1 <= len(values) <= MAX_EXACT or len(set(values)) != len(values):
        raise ValueError("expected one to six distinct symbols")
    for order in permutations(bytes([0, x]) for x in values):
        for tree in shapes(order, 11):
            yield n.encode(tree).hex()
