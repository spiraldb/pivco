# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import census


def row(tree, size, screen, report, ops=None, mode="pha", build="b1", **extra):
    return dict(
        tree=tree,
        bytes=size,
        times_ns=[screen] * 2 + [report] * 2,
        ops=ops or {"Rans": 1.0},
        steps={"Rans@root[onevec]": dict(ns=1.0)},
        mode=mode,
        backend="avx512",
        block=32768,
        build=build,
        input_bytes=400,
        **extra,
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

    def test_speedups_pair_rounds_with_the_family_base(self):
        ref = dict(times_ns=[0, 0, 10, 20])
        self.assertEqual(census.paired(ref, dict(times_ns=[0, 0, 5, 10])), 2.0)
        columns = {"c": [row("@pha", 100, 2, 2), row("x", 104, 1, 1)]}
        table = census.summarize(columns, "pha")
        for name, want in [("+5%", (1.04, 400.0, 2.0)), ("pha", (1.0, 200.0, 1.0))]:
            for got, expected in zip(table[name], want):
                self.assertAlmostEqual(got, expected)

    def test_aa_copy_is_never_picked(self):
        rows = [
            row("@pha", 100, 2, 2),
            row("@aa", 99, 1, 1, aa_of="pha"),
            row("x", 104, 3, 3),
        ]
        self.assertEqual(census.budget_pick(rows, 1)["tree"], "@pha")
        self.assertEqual(census.summarize({"c": rows}, "pha")["+1%"][0], 1.0)
        med, worst, runs = census.noise({"c": rows})
        self.assertEqual(runs, 1)
        self.assertAlmostEqual(med, worst)
        self.assertGreater(worst, 0)

    def test_mixed_families_get_their_own_reference(self):
        runs = {
            "c-ph": [row("@ph", 100, 4, 4, mode="ph"), row("t", 101, 2, 2, mode="ph")],
            "c-pha": [row("@pha", 90, 4, 4), row("u", 91, 1, 1)],
        }
        _, families = census.group(runs)
        self.assertEqual(sorted(families), ["ph", "pha"])
        self.assertAlmostEqual(census.summarize(families["ph"], "ph")["+1%"][2], 2.0)
        self.assertAlmostEqual(census.summarize(families["pha"], "pha")["+5%"][2], 4.0)
        with self.assertRaises(ValueError):
            census.summarize(families["ph"], "pha")
        with self.assertRaises(ValueError):
            census.group({"bad": runs["c-ph"] + runs["c-pha"]})

    def test_mixed_builds_are_rejected(self):
        runs = {
            "a": [row("@pha", 100, 1, 1)],
            "b": [row("@pha", 100, 1, 1, build="b2")],
        }
        with self.assertRaisesRegex(ValueError, "build"):
            census.group(runs)
        with tempfile.TemporaryDirectory() as tmp:
            for name, rows in runs.items():
                Path(tmp, f"{name}.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in rows)
                )
            with patch("sys.argv", ["census.py", tmp]), patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    census.main()

    def test_main_prints_one_table_set_per_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, rows in {
                "c-ph": [row("@ph", 100, 4, 4, mode="ph"), row("@fast", 101, 2, 2, mode="ph")],
                "c-pha": [row("@pha", 90, 4, 4), row("@aa", 90, 4, 4, aa_of="pha")],
            }.items():
                Path(tmp, f"{name}.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in rows)
                )
            out = io.StringIO()
            with patch("sys.argv", ["census.py", tmp]), redirect_stdout(out):
                census.main()
        text = out.getvalue()
        self.assertIn("## ph (1 runs)", text)
        self.assertIn("| pick | size / floor | GB/s | x vs ph |", text)
        self.assertIn("## pha (1 runs)", text)
        self.assertIn("A/A |ln ratio|", text)
        self.assertNotIn("| aa |", text)


if __name__ == "__main__":
    unittest.main()
