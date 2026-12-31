# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

import unittest

import budgets


class BudgetTests(unittest.TestCase):
    def test_trial_union_never_imports_old_timings(self):
        trial = dict(
            measurements=[dict(tree="a"), dict(tree="@default")],
            history=[dict(guided={"a": {}, "b": {}}, random={"c": {}}, blocks=[0])],
        )
        self.assertEqual(budgets.candidates(trial), ["a", "b", "c"])

    def test_wide_trials_include_all_timed_edits(self):
        trial = dict(
            measurements=[dict(tree="a")],
            history=[dict(guided={"b": {}}, wide={"c": {}}, blocks=[0], screened=64)],
        )
        self.assertEqual(budgets.candidates(trial), ["a", "b", "c"])

    def test_fallback_freezes_winner_before_replay(self):
        calls = []

        def measure(wires, rounds, schedule):
            calls.append(schedule)
            rows = []
            for tree, size, ns in [
                ("@default", 110, 6),
                ("fast", 112, 3),
                ("exact", 109, 5),
                ("small", 100, 20),
                ("three", 103, 10),
                ("four", 104, 9),
            ]:
                if tree in ("small", "three", "four") and tree not in wires:
                    continue
                if len(calls) == 4 and tree == "three":
                    ns = 100
                rows.append(
                    dict(
                        tree=tree,
                        bytes=size,
                        names=[tree.lstrip("@")],
                        times=[ns] * rounds,
                        screen_ns=ns,
                    )
                )
            return rows

        result = budgets.experiment(["small", "three", "four"], measure, 2, 8)
        self.assertEqual(len(set(calls)), 4)
        self.assertEqual(result["winners"]["plus_3pct"], "three")
        self.assertEqual(result["winners"]["plus_4pct"], "four")
        self.assertEqual(result["winners"]["keep_3pct"], "exact")
        self.assertEqual(result["limits"]["keep_3pct"], 110)
        self.assertTrue(all(len(r["times"]) == 16 for r in result["replay"]))

    def test_both_model_picks_are_timed_even_when_slow(self):
        def measure(wires, rounds, schedule):
            rows = [("fast", 100, 1, None)]
            rows += [(t, 100, 2 + int(t[1:]), 50 - int(t[1:])) for t in wires if t != "fast"]
            return [
                dict(
                    tree=tree,
                    bytes=size,
                    names=["fast", "exact", "default"] if tree == "fast" else [tree],
                    times=[ns] * rounds,
                    screen_ns=ns,
                    projected_ns=projected,
                    column_ns=1 if tree == "t28" else 100,
                )
                for tree, size, ns, projected in rows
            ]

        result = budgets.experiment([f"t{i}" for i in range(30)], measure, 40, 8)
        timed = {r["tree"] for r in result["measurements"]}
        self.assertIn("t29", timed)
        self.assertIn("t28", timed)
        self.assertNotIn("t27", timed)
        self.assertEqual(result["winners"]["plus_0pct"], "fast")

    def test_size_drift_stops_before_replay(self):
        calls = []

        def measure(wires, rounds, schedule):
            calls.append(schedule)
            return [
                dict(
                    tree="same",
                    names=["fast", "exact", "default"],
                    bytes=len(calls),
                    times=[1] * rounds,
                )
            ]

        with self.assertRaisesRegex(ValueError, "size changed"):
            budgets.experiment(["same"], measure, 1, 8)
        self.assertEqual(calls, [1000, 21000])

    def test_segmented_default_can_determine_the_floor(self):
        rows = [
            dict(names=["default"], bytes=101),
            dict(names=["fast", "exact"], bytes=105),
        ]
        caps = budgets.limits(rows)
        self.assertEqual(caps["plus_0pct"], 101)
        self.assertEqual(caps["keep_3pct"], 104)
