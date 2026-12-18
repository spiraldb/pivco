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


def children(tree):
    if isinstance(tree, tuple):
        return tree
    # Open a flat into two equal parts so we can change its partition too.
    mid = len(tree) // 2 + 1
    return n.packed(tree[1:mid]), n.packed(tree[mid:])


def cut(tree, rng):
    """Randomly expose up to four whole subtrees, leaving deeper nodes intact."""
    parts = [tree]
    while len(parts) < 4:
        options = [i for i, part in enumerate(parts) if n.height(part)]
        if not options:
            break
        i = rng.choice(options)
        parts[i : i + 1] = children(parts[i])
    return parts


def region(tree, rng):
    """Choose a split or flat. Keep the context as wire slices for cheap splicing."""
    before = after = b""
    level = 0
    while isinstance(tree, tuple) and rng.random() < 0.72:
        options = [i for i in (0, 1) if n.height(tree[i])]
        if not options:
            break
        a, b = tree
        before += b"\x01"
        if rng.choice(options):
            before += n.encode(a)
            tree = b
        else:
            after = n.encode(b) + after
            tree = a
        level += 1
    return tree, before, after, level


def rebuild(wire, rng):
    tree, before, after, level = region(n.parse(wire), rng)
    parts = cut(tree, rng)
    orders = list(permutations(parts))
    rng.shuffle(orders)
    for order in orders:
        for replacement in shapes(order, 11 - level):
            yield (before + n.encode(replacement) + after).hex(), "rebuild", level


def regroup(wire, counts, rng):
    """Move symbols across distant branches without changing the split structure."""
    tree, before, after, level = region(n.parse(wire), rng)
    if not isinstance(tree, tuple):
        return
    values = n.symbols(tree)
    popular = sorted(values, key=counts.__getitem__, reverse=True)

    # Reassign the busiest symbols to the cheapest code lengths.
    def depths(node, depth=0):
        if isinstance(node, tuple):
            for child in node:
                yield from depths(child, depth + 1)
        else:
            for x in node[1:]:
                yield depth + n.height(node), x

    slots = bytes(x for d, x in sorted(depths(tree), key=lambda dx: dx[0]))
    for i in range(8):
        if i == 0:
            order = bytes(popular)
        else:
            # Perturb a frequency band, or jump between two distant ranks.
            order = bytearray(slots if i % 2 else popular)
            for _ in range(1 + i // 3):
                a = rng.randrange(len(values))
                b = rng.randrange(len(values)) if i % 3 else (a + 1) % len(values)
                order[a], order[b] = order[b], order[a]
        table = bytes.maketrans(slots, order)

        def remap(node):
            if isinstance(node, tuple):
                return remap(node[0]), remap(node[1])
            return node[:1] + node[1:].translate(table)

        yield (before + n.encode(remap(tree)) + after).hex(), "regroup", level


def restart(counts, rng):
    """Generate an independent tree. Even unlikely orders and splits are reachable."""

    def build(values, depth):
        k = len(values)
        if k == 1:
            return n.packed(values)
        if k >= 4 and k & (k - 1) == 0 and rng.random() < 0.8:
            return n.packed(values, rng.choice([True, False]))
        # Both children have to fit into the remaining code space.
        capacity = 1 << (depth - 1)
        lo, hi = max(1, k - capacity), min(k - 1, capacity)
        if rng.random() < 0.25:
            split = rng.randint(lo, hi)
        else:
            sizes = [1 << i for i in range(k.bit_length()) if lo <= 1 << i <= hi]
            split = rng.choice(sizes)
            if rng.random() < 0.5:
                split = k - split
        return build(values[:split], depth - 1), build(values[split:], depth - 1)

    order = sorted(counts, key=counts.__getitem__, reverse=True)
    for i in range(12):
        values = order.copy()
        if i % 3 == 1:
            rng.shuffle(values)
        elif i % 3 == 2:
            values.sort()
        yield n.encode(build(bytes(values), 11)).hex(), "restart", 0
