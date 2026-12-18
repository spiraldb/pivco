# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

import random
import unittest

import neighbors as n
import refine


class Edits(unittest.TestCase):
    def test_same_symbols_legal_depth_and_reversible_encoding(self):
        def leaf(x):
            return bytes([0, x])

        deep = leaf(0)
        for i in range(1, 12):
            deep = (leaf(i), deep)
        for tree in [
            deep,
            n.packed(bytes(range(256))),
            n.packed(bytes(range(4)), True),
            ((leaf(0), leaf(1)), (leaf(2), leaf(3))),
        ]:
            wire = n.encode(tree).hex()
            self.assertEqual(n.parse(wire), tree)
            moves = list(n.neighbors(wire))
            self.assertTrue(moves)
            for other, _, _ in moves:
                changed = n.parse(other)
                self.assertLessEqual(n.height(changed), 11)
                self.assertCountEqual(n.symbols(changed), n.symbols(tree))
                self.assertEqual(n.encode(changed).hex(), other)
                self.assertNotEqual(other, wire)

    def test_truncated_wire(self):
        with self.assertRaisesRegex(ValueError, "truncated"):
            list(n.neighbors("0100"))

    def test_recover_exhaustive_adv_engine_minimum(self):
        # The fixed-order model discarded this size winner, one rotation away.
        seed = "0101010000010002000d00340032"
        omitted = "01010000010002000d0100340032"
        self.assertIn((omitted, "rotate", 0), list(n.neighbors(seed)))

    def test_layout_alternatives_and_invalid_depth(self):
        wire = "0200010203"
        moves = {op: w for w, op, _ in n.neighbors(wire)}
        self.assertEqual(moves["layout"], "1200010203")
        self.assertIn((wire, "flatten", 0), list(n.neighbors(moves["expand"])))
        with self.assertRaises(ValueError):
            n.parse("010000" * 12 + "0001")


class Feedback(unittest.TestCase):
    def test_feedback_changes_parent_and_equal_budgets(self):
        seed = "0101010000010002000d00340032"
        preferred = "01010000010002000d0100340032"

        def measure(wires, rounds):
            return [
                dict(
                    tree=w,
                    names=["fast", "exact"] if w == seed else [],
                    bytes=9 if w == preferred else 10,
                    times=[1] * rounds,
                )
                for w in sorted(set(wires) | {seed})
            ]

        pools, history = refine.explore(
            measure, {seed: "seed"}, 3, 4, random.Random(210)
        )
        self.assertEqual(len(pools["guided"]), len(pools["random"]))
        self.assertIn(preferred, history[0]["guided"])
        self.assertEqual(next(iter(history[1]["guided"].values()))["parent"], preferred)
        for arm in ["guided", "random"]:
            seen = {seed}
            for step in history:
                self.assertTrue(seen.isdisjoint(step[arm]))
                self.assertTrue(all(m["parent"] in seen for m in step[arm].values()))
                seen.update(step[arm])
            self.assertEqual(seen, set(pools[arm]))

    def test_exhaustion_and_deduplication(self):
        seed = "0100000001"

        def measure(wires, rounds):
            return [
                dict(
                    tree=w,
                    names=["fast", "exact"] if w == seed else [],
                    bytes=10,
                    times=[1] * rounds,
                )
                for w in set(wires) | {seed}
            ]

        pools, h = refine.explore(measure, {seed: "seed"}, 5, 12, random.Random(0))
        self.assertEqual(len(h), 1)
        self.assertEqual(len(pools["guided"]), 2)
