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

    def test_color_requires_five_of_six_changes_past_the_noise_cutoff(self):
        def show(base):
            return fmt_speedup([100] * 6, base, value="3.00")

        self.assertEqual(show([105] * 5 + [80]), "3.00 (🟢 +5.0%)")
        self.assertEqual(show([95] * 5 + [120]), "3.00 (🔴 -5.0%)")
        self.assertEqual(show([110] * 4 + [104, 90]), "3.00 (+10.0%)")
        self.assertEqual(show([90] * 4 + [96, 110]), "3.00 (-10.0%)")
        self.assertEqual(show([104] * 6), "3.00 (+4.0%)")

    def test_layout_noise_is_not_colored(self):
        # Paired encode speedups from a bench/all run whose head and base had the
        # same codec code (AVX2, bytes-16k fast-pha). All six pairs agree.
        ratios = [1.0359, 1.0488, 1.0424, 1.0428, 1.0199, 1.0354]
        shown = fmt_speedup([100] * 6, [100 * r for r in ratios], value="1.70")
        self.assertEqual(shown, "1.70 (+3.9%)")

    def test_single_pair_uses_the_same_cutoff(self):
        self.assertEqual(fmt_speedup([100], [104], value="3.00"), "3.00 (+4.0%)")
        self.assertEqual(fmt_speedup([100], [106], value="3.00"), "3.00 (🟢 +6.0%)")

    def test_sum_inputs_within_each_process(self):
        rows = [{"ns": [1, 9, 1]}, {"ns": [9, 1, 9]}]
        self.assertEqual(totals(rows, "ns"), [10, 10, 10])

    def test_single_pair_and_unmatched_input(self):
        self.assertEqual(fmt_speedup([120], [90]), "-25.0%")
        self.assertEqual(fmt_speedup([120], None), "–")
        with self.assertRaises(ValueError):
            fmt_speedup([120, 100], [90])
