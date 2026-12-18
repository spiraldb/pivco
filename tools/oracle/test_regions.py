# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

import unittest

import exhaustive
import regions


class Regions(unittest.TestCase):
    def test_active_alphabet_counts(self):
        # Ordered shapes follow the Catalan recurrence, plus two flats at 4.
        for size, expected in enumerate((1, 2, 12, 168, 2160, 38880), 1):
            values = bytes(range(size))
            wires = list(regions.exhaustive(values))
            self.assertEqual(len(wires), expected)
            self.assertEqual(len(set(wires)), expected)
        for invalid in (b"", b"aba", b"abcdefg"):
            with self.assertRaises(ValueError):
                list(regions.exhaustive(invalid))

    def test_incomplete_sweep_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            exhaustive.enumerate_sizes(b"abc", lambda wires: {w: 1 for w in wires[1:]})
