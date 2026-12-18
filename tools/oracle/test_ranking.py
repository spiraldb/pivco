# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

import unittest

import ranking


def row(tree, size, prediction, screen, confirm):
    return dict(
        tree=tree,
        bytes=size,
        projected_ns=prediction,
        screen_ns=screen,
        confirm_ns=confirm,
        times=[screen, screen, confirm, confirm],
    )


class Ranking(unittest.TestCase):
    def test_selection_does_not_peek_at_holdout(self):
        run = dict(
            case=dict(name="sample", block=100, backend="neon"),
            input_bytes=200,
            limits=dict(cap=40),
            measurements=[
                row("model", 40, 5, 20, 10),
                row("time", 39, 10, 10, 20),
                row("too large", 41, 1, 1, 1),
                row("@default", 38, None, 1, 1),
            ],
        )
        result = ranking.assess(run, "cap")
        self.assertEqual(result["candidates"], 2)
        self.assertEqual(result["median_error"], 0)
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["speedup"], 0.5)
        run["limits"]["cap"] = 38
        self.assertIsNone(ranking.assess(run, "cap")["speedup"])

    def test_ties_and_small_differences(self):
        a = row("a", 1, 1, 100, 100)
        b = row("b", 1, 1, 110, 110)
        c = row("c", 1, 2, 101, 101)
        self.assertEqual(ranking.agreement([a, b, c]), (0, 1))
