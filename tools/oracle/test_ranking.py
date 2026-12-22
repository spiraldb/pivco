# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import oracle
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
    def test_cli_validates_reports_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "first.json"
            out = root / "ranking.jsonl"
            run = dict(schema=oracle.SCHEMA, system={}, script="one")
            argv = ["ranking.py", tmp, "--jsonl", str(out)]
            with patch("sys.argv", argv), patch("sys.stderr"), patch("builtins.print"):
                path.write_text(json.dumps(run))
                with self.assertRaises(SystemExit):
                    ranking.main()
                run.update(
                    case=dict(name="one", backend="neon", block=100, mode="pha"),
                    limits=dict(keep_3pct=50),
                    measurements=[],
                )
                path.write_text(json.dumps(run))
                run["case"]["backend"] = "avx2"
                other = root / "second.json"
                other.write_text(json.dumps(run))
                with self.assertRaises(SystemExit):
                    ranking.main()
                self.assertFalse(out.exists())
                other.unlink()
                ranking.main()
                first = json.loads(out.read_text().splitlines()[0])
                self.assertIsNone(first["speedup"])
                self.assertEqual(first["mode"], "pha")
                with self.assertRaises(FileExistsError):
                    ranking.main()

    def test_older_reports_only_support_projected_ranking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = dict(
                schema=oracle.SCHEMA,
                system={},
                script="one",
                case=dict(name="sample", block=100, backend="neon", mode="pha"),
                input_bytes=200,
                limits=dict(keep_3pct=40),
                measurements=[row("a", 40, 5, 20, 10)],
            )
            (root / "sample.json").write_text(json.dumps(report))
            out = root / "ranking.jsonl"
            argv = ["ranking.py", tmp, "--jsonl", str(out)]
            with patch("sys.argv", argv + ["--model", "column"]), patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    ranking.main()
            self.assertFalse(out.exists())
            with patch("sys.argv", argv), patch("builtins.print"):
                ranking.main()
            self.assertEqual(json.loads(out.read_text())["model"], "projected")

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
        table = ranking.summary([result], "cap")
        self.assertIn("| neon | cap | 1 | 1/1 | 0.0% | -50.0% | -50.0% |", table)
        run["limits"]["cap"] = 38
        empty = ranking.assess(run, "cap")
        self.assertIsNone(empty["speedup"])
        self.assertIn("| neon | cap | 0 |", ranking.summary([empty], "cap"))

    def test_ties_and_small_differences(self):
        a = row("a", 1, 1, 100, 100)
        b = row("b", 1, 1, 110, 110)
        c = row("c", 1, 2, 101, 101)
        self.assertEqual(ranking.agreement([a, b, c]), (0, 1))

    def test_column_estimate_includes_the_short_last_block_once(self):
        run = dict(
            case=dict(name="sample", block=100, backend="neon"),
            input_bytes=150,
            limits=dict(cap=40),
            measurements=[
                dict(row("a", 40, 5, 20, 30), column_ns=30),
                dict(row("b", 39, 10, 10, 20), column_ns=20),
                dict(row("@default", 38, None, 1, 1), column_ns=1),
            ],
        )
        self.assertEqual(ranking.assess(run, "cap")["predicted"], "a")
        result = ranking.assess(run, "cap", "column")
        self.assertEqual(result["candidates"], 2)
        self.assertEqual(result["predicted"], "b")
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["median_error"], 0)
