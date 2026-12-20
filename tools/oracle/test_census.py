# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

import unittest

import census


def row(tree, size, screen, report, ops=None):
    return dict(
        tree=tree,
        bytes=size,
        times_ns=[screen] * 2 + [report] * 2,
        ops=ops or {"Rans": 1.0},
        steps={"Rans@root[onevec]": dict(ns=1.0)},
    )


class CensusTests(unittest.TestCase):
    def test_budget_caps_round_down(self):
        rows = [row("small", 100, 9, 9), row("plus1", 101, 5, 5), row("plus2", 102, 1, 1)]
        self.assertEqual(census.budget_pick(rows, 1)["tree"], "plus1")
        rows[1]["bytes"] = 102
        self.assertEqual(census.budget_pick(rows, 1)["tree"], "small")

    def test_pick_ignores_report_rounds(self):
        rows = [row("a", 100, 2, 1), row("b", 100, 1, 9)]
        self.assertEqual(census.budget_pick(rows, 5)["tree"], "b")

    def test_shares_sum_to_one(self):
        r = row("a", 1, 1, 1, ops={"TwoVectors": 3.0, "Rans": 1.0, "Node": 0.5})
        self.assertAlmostEqual(sum(census.shares(r).values()), 1.0)
        self.assertAlmostEqual(census.shares(r)["TwoVectors"], 3.0 / 4.5)
        self.assertEqual(census.shares(r, "steps"), {"Rans@root[onevec]": 1.0})

    def test_speedups_pair_rounds_with_reference(self):
        ref = dict(times_ns=[0, 0, 10, 20])
        self.assertEqual(census.paired(ref, dict(times_ns=[0, 0, 5, 10])), 2.0)
        columns = {
            "c-32768-avx512": ([row("@pha", 100, 2, 2), row("x", 104, 1, 1)], 400),
        }
        table = census.summarize(columns)
        for name, want in [("+5%", (1.04, 400.0, 2.0)), ("pha", (1.0, 200.0, 1.0))]:
            for got, expected in zip(table[name], want):
                self.assertAlmostEqual(got, expected)


if __name__ == "__main__":
    unittest.main()
