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

    def test_aa_row_is_never_picked(self):
        rows = [row("@pha", 100, 5, 5), row("@aa", 100, 1, 1), row("x", 101, 3, 3)]
        rows[1]["aa_of"] = "pha"
        self.assertEqual(census.budget_pick(rows, 1)["tree"], "x")
        table = census.summarize({"c-32768-avx512": (rows, 500)})
        self.assertNotIn("aa", table)
        self.assertEqual(set(table), {"+1%", "+5%", "+20%", "+50%", "pha"})

    def test_noise_reads_aa_rows(self):
        columns = {}
        for name, ratio in [("a", 1.02), ("b", 0.95)]:
            ref = dict(tree="@pha", labels=["pha"], times_ns=[1, 1, 10, 10])
            copy = dict(tree="@aa", aa_of="pha", times_ns=[1, 1, 10 / ratio, 10 / ratio])
            columns[name] = ([ref, copy], 1)
        columns["none"] = ([dict(tree="@pha", labels=["pha"], times_ns=[1, 1, 1, 1])], 1)
        mid, top, n = census.noise(columns)
        logs = sorted([abs(census.math.log(1.02)), abs(census.math.log(0.95))])
        self.assertAlmostEqual(mid, sum(logs) / 2)
        self.assertAlmostEqual(top, logs[1])
        self.assertEqual(n, 2)
        self.assertIsNone(census.noise({"none": columns["none"]}))

    def test_mode_gap_uses_tier_limit(self):
        mode = row("@small", 103, 4, 4)
        mode["tier_pct"] = 5
        rows = [row("floor", 100, 9, 9), row("a", 104, 2, 2), row("b", 106, 1, 1), mode]
        pct, size, _, gap, worst, n, own, total = census.modes({"c": (rows, 400)})["small"]
        self.assertEqual((pct, n, own, total), (5, 1, 1, 1))
        self.assertAlmostEqual(size, 1.03)
        self.assertAlmostEqual(gap, 0.5)
        self.assertAlmostEqual(worst, 0.5)
        mode["bytes"] = 106
        self.assertEqual(census.modes({"c": (rows, 400)})["small"][5], 0)
        self.assertEqual(census.modes({"c": (rows[:3], 400)}), {})

    def test_mode_limit_against_encoder_floor(self):
        # The pool floor (a candidate tree) is below every encoder row; `@pha` sets the encoder
        # floor, and the `@aa` copy never does.
        mode = row("@xsmall", 104, 4, 4)
        mode["tier_pct"] = 1
        rows = [row("floor", 100, 9, 9), row("@pha", 103, 5, 5), row("@aa", 90, 5, 5), mode]
        table = census.modes({"c": (rows, 400)})["xsmall"]
        self.assertEqual(table[5:], (0, 1, 1))
        mode["bytes"] = 105
        self.assertEqual(census.modes({"c": (rows, 400)})["xsmall"][5:], (0, 0, 1))


if __name__ == "__main__":
    unittest.main()
