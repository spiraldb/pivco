# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

import vs_c_report

COLUMNS = (
    "input mode bytes ours_size c_size ours_encode_ns c_encode_ns ours_decode_ns c_decode_ns"
)
ROWS = [
    "a.u8 ph 1000 400 410 100 120 10 12",
    "a.u8 pha 1000 380 390 110 130 11 14",
    "b ph 2000 1500 1490 300 250 30 28",
    "b pha 2000 1480 1470 320 270 32 30",
]


def write(tmp, name, rows):
    path = os.path.join(tmp, name)
    with open(path, "w") as f:
        for line in (COLUMNS, *rows):
            f.write("\t".join(line.split()) + "\n")
    return path


def run(argv):
    out = io.StringIO()
    with mock.patch.object(sys, "argv", ["vs_c_report.py", *argv]):
        with contextlib.redirect_stdout(out):
            vs_c_report.main()
    return out.getvalue()


def render(*args):
    with tempfile.TemporaryDirectory() as tmp:
        path = write(tmp, "head.tsv", ROWS)
        return run([path, "--base", path, *args])


class SummaryOnly(unittest.TestCase):
    def test_full_report_lists_every_case(self):
        report = render()
        self.assertIn("<details><summary>All 4 cases</summary>", report)
        self.assertIn("| `b` | pha |", report)

    def test_summary_keeps_aggregates_and_worst_cases(self):
        full = render("--footer", "[All cases](run)")
        summary = render("--footer", "[All cases](run)", "--summary-only")
        self.assertNotIn("All 4 cases", summary)
        self.assertNotIn("| `b` | pha |", summary)
        self.assertIn("| `pha` |", summary)
        self.assertIn("Slowest encode against C: `b`", summary)
        self.assertIn("Breakdown: byte columns vs text & binary", summary)
        self.assertTrue(summary.rstrip().endswith("[All cases](run)"))
        # Everything above the per-case table is unchanged.
        cut = full.index("\n\n<details><summary>All 4 cases")
        self.assertEqual(summary.removesuffix("\n\n[All cases](run)\n"), full[:cut])


def rows_with_encode(ours, c):
    return [f"a.u8 ph 1000 400 410 {ours} {c} 10 12"]


class PairedRuns(unittest.TestCase):
    def test_pair_before_taking_median(self):
        # Paired changes are +10%, +100% and +5%. Dividing the medians of the
        # two builds (130 and 210 ns) would report +61.5%.
        head_ns, base_ns = [100, 130, 200], [110, 260, 210]
        with tempfile.TemporaryDirectory() as tmp:
            heads = [
                write(tmp, f"head-{i}.tsv", rows_with_encode(ns, 100))
                for i, ns in enumerate(head_ns)
            ]
            bases = [
                write(tmp, f"base-{i}.tsv", rows_with_encode(ns, 100))
                for i, ns in enumerate(base_ns)
            ]
            report = run([*heads, "--base", *bases])
        self.assertIn("median of 3 alternating pairs", report)
        self.assertIn("| a.u8 | ph | 400 | 0.00% | 1.02 | 1.30 | +10.0% |", report.replace("`", ""))

    def test_vs_c_quotient_is_the_median_within_processes(self):
        with tempfile.TemporaryDirectory() as tmp:
            heads = [
                write(tmp, "h1.tsv", rows_with_encode(100, 50)),
                write(tmp, "h2.tsv", rows_with_encode(300, 200)),
                write(tmp, "h3.tsv", rows_with_encode(200, 100)),
            ]
            merged = vs_c_report.load_runs(heads)
        row = merged["a.u8", "ph"]
        self.assertEqual(row["ours_encode_ns"], 200)
        self.assertEqual(row["encode"], 2.0)
        self.assertEqual(row["runs"]["ours_encode_ns"], [100, 300, 200])

    def test_runs_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            head = write(tmp, "head.tsv", ROWS)
            other = write(tmp, "other.tsv", ROWS[:1] + ["a.u8 pha 1000 381 390 110 130 11 14"])
            with self.assertRaises(ValueError):
                vs_c_report.load_runs([head, other])
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                run([head, head, "--base", head])


if __name__ == "__main__":
    unittest.main()
