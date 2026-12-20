# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

import unittest

import gaps


class GapTests(unittest.TestCase):
    def test_uses_default_and_preserves_a_slow_replay(self):
        result = dict(
            case=dict(name="data", backend="neon", mode="ph", block=32768),
            input_bytes=1200,
            limits=dict(keep_3pct=90),
            winners=dict(keep_3pct="pick"),
            replay=[
                dict(
                    tree="@default",
                    bytes=90,
                    confirm_ns=100,
                    times=[200, 200, 100, 100],
                ),
                dict(tree="pick", bytes=87, confirm_ns=125, times=[100, 100, 125, 125]),
            ],
        )
        row = gaps.comparison(result, "keep_3pct")
        self.assertEqual(row["speedup"], 0.8)
        self.assertEqual((row["mode"], row["block"]), ("ph", 32768))
        self.assertEqual(row["default_gbs"], 12)
        self.assertEqual(row["candidate_gbs"], 9.6)
        result["limits"]["keep_3pct"] = 86
        with self.assertRaises(ValueError):
            gaps.comparison(result, "keep_3pct")
