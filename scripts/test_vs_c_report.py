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


def render(*args):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "head.tsv")
        with open(path, "w") as f:
            for line in (COLUMNS, *ROWS):
                f.write("\t".join(line.split()) + "\n")
        out = io.StringIO()
        argv = ["vs_c_report.py", path, "--base", path, *args]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
            vs_c_report.main()
        return out.getvalue()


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


if __name__ == "__main__":
    unittest.main()
