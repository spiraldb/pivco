# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

import random
import unittest
from collections import Counter
from unittest.mock import patch

import neighbors as n
import regions
import wide


class Regions(unittest.TestCase):
    def test_rebuild_can_skip_an_intermediate_tree(self):
        wire = n.packed(b"abcd").hex()
        jumps = {w for w, _, _ in regions.rebuild(wire, random.Random(42))}
        self.assertEqual(jumps, set(regions.exhaustive(b"abcd")))
        local = {w for w, _, _ in n.neighbors(wire)}
        target = n.encode((n.packed(b"c"), (n.packed(b"d"), n.packed(b"ba")))).hex()
        self.assertIn(target, jumps - local)

    def test_region_depth_and_symbol_invariants(self):
        rng = random.Random(210)
        deep = n.packed(b"\x00")
        for i in range(1, 12):
            deep = (n.packed(bytes([i])), deep)
        for tree in (
            deep,
            (deep[1], n.packed(b"abcd")),
            n.packed(bytes(range(256))),
            (n.packed(b"abcd", True), n.packed(b"ef")),
        ):
            counts = Counter(n.symbols(tree))
            wire = n.encode(tree).hex()
            for _ in range(6):
                for stream in (
                    regions.restart(counts, rng),
                    regions.rebuild(wire, rng),
                    regions.regroup(wire, counts, rng),
                ):
                    for result, _, _ in stream:
                        actual = n.parse(result)
                        self.assertEqual(Counter(n.symbols(actual)), counts)
                        self.assertLessEqual(n.height(actual), 11)


class Pruning(unittest.TestCase):
    def test_sample_scale_only_applies_to_block_data(self):
        flat = n.packed(b"abcd").hex()
        split = n.encode((n.packed(b"ab"), n.packed(b"cd"))).hex()
        pool = {flat: dict(tree=flat, names=["fast", "exact"], bytes=100, screen_ns=1)}
        # The split tree occupies four more aligned bytes and saves one per sample.
        scores = {flat: (50, 0), split: (53, 0)}
        draws = {split: dict(parent=flat, op="expand")}
        picked = wide.shortlist(draws, scores, pool, 10, 1, random.Random(0))
        self.assertEqual(picked[split]["size"], 94)
        self.assertEqual(picked[split]["latency"], 1)

    def test_model_cannot_exclude_every_badly_ranked_jump(self):
        pool = {
            "seed": dict(tree="seed", names=["fast", "exact"], bytes=100, screen_ns=1)
        }
        draws = {str(i): dict(parent="seed", op="rotate") for i in range(10)}
        draws["jump"] = dict(parent=None, op="restart")
        scores = {str(i): (i + 1, i + 1) for i in range(10)}
        scores.update(seed=(100, 100), jump=(1000, 1000))
        picked = wide.shortlist(draws, scores, pool, 1, 6, random.Random(3))
        self.assertEqual(len(picked), 6)
        self.assertEqual(picked["jump"]["via"], "wildcard")
        self.assertIn("0", picked)

    def test_audit_stops_at_ties(self):
        graph = {"a": ["b", "c"], "c": ["b", "d"]}
        size = dict(a=12, b=10, c=8, d=8)

        def edges(w):
            return ((v, "edit", 0) for v in graph[w])

        with patch.object(n, "neighbors", edges):
            path = wide.descend("a", lambda ws: {w: size[w] for w in ws})
        self.assertEqual([p["tree"] for p in path], ["a", "c"])
        self.assertEqual(path[-1]["ties"], 1)
        self.assertEqual(path[-1]["neighbors"], 2)

    def test_budgets_and_independent_finalists(self):
        from types import SimpleNamespace
        import refine

        data = b"abcde" * 12
        seed = n.encode((n.packed(b"a"), n.packed(b"bcde"))).hex()
        args = SimpleNamespace(width=6, factor=10, steps=5, seed=0, rounds=16)
        calls = []

        def measure(wires, rounds=8):
            calls.append((set(wires), rounds))
            return [
                dict(
                    tree=w,
                    names=["fast", "exact"] if w == seed else [],
                    bytes=len(w),
                    times=[1] * rounds,
                    screen_ns=1,
                )
                for w in sorted(set(wires) | {seed})
            ]

        def score(sample, wires):
            return {w: (len(w), 1) for w in wires}

        initial = refine.normalized(measure([seed]))
        pools, history, distinct, _, targets, _ = wide.race(
            args, dict(block=10), data, Counter(data), initial, score, measure
        )
        self.assertGreater(distinct, 30)
        for arm in ("guided", "wide"):
            seen = {seed}
            for step in history:
                self.assertEqual(len(step[arm]), len(step["guided"]))
                self.assertLessEqual(len(step[arm]), args.width)
                self.assertTrue(seen.isdisjoint(step[arm]))
                self.assertTrue(
                    all(
                        m["parent"] is None or m["parent"] in seen
                        for m in step[arm].values()
                    )
                )
                seen.update(step[arm])
            self.assertEqual(set(pools[arm]), seen)
        self.assertEqual(calls[-2][1], 16)
        self.assertEqual(
            calls[-1], ({t["tree"] for a in targets.values() for t in a.values()}, 32)
        )
