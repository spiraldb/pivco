# SPDX-License-Identifier: Apache-2.0
import unittest

import paired


def fixture():
    rows = []
    for source in ("a", "b", "c"):
        for name, size, flat, cpu, gpu in [
            ("flat", 100, 1, 8, 14), ("merge", 110, 0, 12, 6), ("over", 111, 0, 1, 1)
        ]:
            rows.append(dict(name=name, input_sha256=source, bytes=size, raw_bytes=1000,
                             screen_ns=[gpu]*2, replay_ns=[gpu]*2,
                             paired=dict(features=dict(output=1000, flat=flat, merge=1-flat),
                                         cpu_screen_ns=[cpu]*2, cpu_replay_ns=[cpu]*2)))
    return rows


class PairedTests(unittest.TestCase):
    def test_device_choices_and_budget(self):
        rows = fixture()
        identity = {"paired_cpu": "test"}
        result = paired.calibrate(rows, identity, 10)
        picks = result["leave_input_out"]["a"]
        self.assertEqual(picks["cpu"]["name"], "flat")
        self.assertEqual(picks["gpu"]["name"], "merge")
        self.assertEqual(paired.calibrate(rows, identity, 0)["leave_input_out"]["a"]["gpu"]["bytes"], 100)
        rows[0]["screen_ns"] = [0.01, 0.01]
        self.assertEqual(paired.calibrate(rows, identity, 10)["leave_input_out"]["a"], picks)

    def test_gpu_prefers_smaller_prediction_within_one_percent(self):
        rows = fixture()
        for row in rows:
            cost = 100 if row["name"] == "merge" else 100.9
            row["screen_ns"] = [cost, cost]
            row["paired"]["cpu_screen_ns"] = [cost, cost]
        choices = paired.calibrate(rows, {"paired_cpu": "test"}, 10)["leave_input_out"]["a"]
        self.assertEqual(choices["gpu"]["name"], "flat")
        self.assertEqual(choices["cpu"]["name"], "merge")
        self.assertEqual(choices["shared"]["name"], "merge")

    def test_shared_normalizes_across_devices_and_ignores_over_budget_rows(self):
        rows = []
        for source in ("a", "b", "c"):
            for name, cpu, gpu, size in [
                ("cpu", 1000, 30, 100), ("gpu", 2000, 10, 105),
                ("middle", 1200, 12, 110), ("over", 100, 15, 111),
            ]:
                rows.append(dict(name=name, input_sha256=source, bytes=size, raw_bytes=1000,
                                 screen_ns=[gpu] * 2, replay_ns=[gpu] * 2,
                                 paired=dict(features=dict(output=1000, merges=cpu, ranks=gpu),
                                             cpu_screen_ns=[cpu] * 2, cpu_replay_ns=[cpu] * 2)))
        result = paired.calibrate(rows, {"paired_cpu": "test"}, 10)
        choices = result["leave_input_out"]["a"]
        self.assertEqual(choices["cpu"]["name"], "cpu")
        self.assertEqual(choices["gpu"]["name"], "gpu")
        self.assertEqual(choices["shared"]["name"], "middle")

    def test_replay_is_only_for_evaluation(self):
        rows = fixture()
        identity = {"paired_cpu": "test"}
        before = paired.calibrate(rows, identity, 10)
        rows[0]["paired"]["cpu_replay_ns"] = [999, 999]
        rows[1]["replay_ns"] = [999, 999]
        after = paired.calibrate(rows, identity, 10)
        self.assertEqual(before["weights"], after["weights"])
        for target in (*paired.TARGETS, "shared"):
            self.assertEqual(before["leave_input_out"]["a"][target]["name"],
                             after["leave_input_out"]["a"][target]["name"])

    def test_bad_observations(self):
        for values in ([1], [-1, 1], [1, float("nan")]):
            rows = fixture()
            rows[0]["paired"]["cpu_screen_ns"] = values
            with self.assertRaises(ValueError):
                paired.calibrate(rows, {"paired_cpu": "test"}, 10)
