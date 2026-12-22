# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
"""Local Pivco tree edits. Tuples are splits, bytes are leaf or flat records."""

from collections import deque


def parse(wire):
    data = iter(bytes.fromhex(wire))

    def read(depth):
        tag = next(data)
        if tag == 1 and depth < 11:
            return read(depth + 1), read(depth + 1)
        if tag != 0 and not (2 <= tag <= 8 or 18 <= tag <= 23):
            raise ValueError("invalid opcode")
        width = tag & 15
        if depth + width > 11:
            raise ValueError("tree is too deep")
        symbols = bytes([next(data) for _ in range(1 << width)])
        return bytes([tag]) + symbols

    try:
        tree = read(0)
    except StopIteration as exc:
        raise ValueError("truncated tree") from exc
    if next(data, None) is not None:
        raise ValueError("trailing tree data")
    return tree


def encode(tree):
    if isinstance(tree, bytes):
        return tree
    return b"\x01" + encode(tree[0]) + encode(tree[1])


def height(tree):
    if isinstance(tree, bytes):
        return tree[0] & 15
    return 1 + max(height(tree[0]), height(tree[1]))


def symbols(tree):
    if isinstance(tree, bytes):
        return tree[1:]
    return symbols(tree[0]) + symbols(tree[1])


def packed(values, vertical=False):
    width = len(values).bit_length() - 1
    if width == 1:
        return packed(values[:1]), packed(values[1:])
    return bytes([width + (16 if vertical and 2 <= width <= 7 else 0)]) + values


def edits(tree):
    if isinstance(tree, bytes):
        if tree[0] == 0:
            return
        if tree[0] != 8:
            yield "layout", bytes([tree[0] ^ 16]) + tree[1:]
        values = tree[1:]
        mid = len(values) // 2
        yield "expand", (packed(values[:mid]), packed(values[mid:]))
        return

    left, right = tree
    if isinstance(left, tuple):
        a, b = left
        yield "rotate", (a, (b, right))
    if isinstance(right, tuple):
        b, c = right
        yield "rotate", ((left, b), c)
    values = symbols(tree)
    if len(values) >= 4 and (len(values) & (len(values) - 1)) == 0:
        yield "flatten", packed(values)
        if len(values) < 256:
            yield "flatten", packed(values, True)
    yield "reverse", (right, left)
    # Exchange the two boundary symbols without changing the tree shape.
    a, b = symbols(left)[-1], symbols(right)[0]
    if len(values) > 2:
        table = bytes.maketrans(bytes([a, b]), bytes([b, a]))

        def exchange(node):
            if isinstance(node, bytes):
                return node[:1] + node[1:].translate(table)
            return exchange(node[0]), exchange(node[1])

        yield "exchange", exchange(tree)


def neighbors(wire):
    """Visit shallow edits first. A rotation may exceed the wire depth limit."""
    root = parse(wire)
    queue = deque([(root, b"", b"", 0)])
    while queue:
        node, prefix, suffix, level = queue.popleft()
        for op, replacement in edits(node):
            if level + height(replacement) <= 11:
                yield (prefix + encode(replacement) + suffix).hex(), op, level
        if isinstance(node, tuple):
            a, b = node
            queue.append((a, prefix + b"\x01", encode(b) + suffix, level + 1))
            queue.append((b, prefix + b"\x01" + encode(a), suffix, level + 1))
