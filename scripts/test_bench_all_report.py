# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

import unittest

from bench_all_report import fmt_speedup, totals


class PairedReport(unittest.TestCase):
    def test_pair_before_taking_median(self):
        # Paired changes are +10%, +20%, +30%, +40%, +50%. Dividing
        # the two medians instead would report +40%.
        head = [100, 200, 400, 300, 500]
        base = [110, 240, 520, 420, 750]
        self.assertEqual(fmt_speedup(head, base), "+30.0% [+20.0%, +40.0%]")
        self.assertEqual(fmt_speedup(head, base, value="3.00"), "3.00 (🟢 +30.0%)")

    def test_color_requires_five_of_six_changes_in_the_same_direction(self):
        def show(base):
            return fmt_speedup([100] * 6, base, value="3.00")

        self.assertEqual(show([102] * 5 + [80]), "3.00 (🟢 +2.0%)")
        self.assertEqual(show([98] * 5 + [120]), "3.00 (🔴 -2.0%)")
        self.assertEqual(show([105] * 4 + [101, 95]), "3.00 (+5.0%)")
        self.assertEqual(show([95] * 4 + [99, 105]), "3.00 (-5.0%)")
        self.assertEqual(show([101] * 6), "3.00 (+1.0%)")

    def test_sum_inputs_within_each_process(self):
        rows = [{"ns": [1, 9, 1]}, {"ns": [9, 1, 9]}]
        self.assertEqual(totals(rows, "ns"), [10, 10, 10])

    def test_single_pair_and_unmatched_input(self):
        self.assertEqual(fmt_speedup([120], [90]), "-25.0%")
        self.assertEqual(fmt_speedup([120], None), "–")
        with self.assertRaises(ValueError):
            fmt_speedup([120, 100], [90])
