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
        self.assertIn("Breakdown by input type", summary)
        self.assertTrue(summary.rstrip().endswith("[All cases](run)"))
        # Everything above the per-case table is unchanged.
        cut = full.index("\n\n<details><summary>All 4 cases")
        self.assertEqual(summary.removesuffix("\n\n[All cases](run)\n"), full[:cut])


ENTROPY_ROWS = [
    "jpeg.ac pha 1000 500 520 1000 2000 100 200",
    "jpeg.dc pha 1000 300 280 1000 2000 100 200",
    "png.logos pha 4000 2000 2000 2000 4000 400 800",
    "zstd.xml.ll pha 2000 900 900 1000 1000 200 200",
    "zstd.xml.ll ph 2000 950 900 900 900 180 180",
    "a.u8 pha 1000 380 390 110 130 11 14",
    "b pha 2000 1480 1470 320 270 32 30",
]


class EntropyStreams(unittest.TestCase):
    def report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write(tmp, "head.tsv", ENTROPY_ROWS)
            return run([path, "--summary-only"])

    def test_pha_streams_grouped_by_format(self):
        report = self.report()
        table = report[report.index("### PHA entropy streams (MB/s)") :]
        # JPEG: 2,000 bytes in 2,000 ns of Rust encode is 1,000 MB/s; 800 bytes
        # against C's 800 is 0.00%.
        self.assertIn("| JPEG internal symbols | 1,000 | 500 | 10,000 | 5,000 | 0.00% |", table)
        self.assertIn("| PNG residuals | 2,000 | 1,000 | 10,000 | 5,000 | 0.00% |", table)
        # Only the PHA row counts, not the PH row of the same stream.
        self.assertIn("| Zstd internal symbols | 2,000 | 2,000 | 10,000 | 10,000 | 0.00% |", table)

    def test_breakdown_separates_entropy_streams(self):
        report = self.report()
        self.assertIn("| entropy streams (4) | pha |", report)
        self.assertIn("| entropy streams (1) | ph |", report)
        self.assertIn("| text and binary (1) | pha |", report)
        self.assertIn("| byte columns (1) | pha |", report)

    def test_no_table_without_entropy_streams(self):
        self.assertNotIn("PHA entropy streams", render("--summary-only"))


if __name__ == "__main__":
    unittest.main()
