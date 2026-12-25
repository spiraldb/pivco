# SPDX-License-Identifier: Apache-2.0
"""GPU oracle selection/calibration tests; no CUDA installation required."""
import copy
import json
import tempfile
from pathlib import Path
import unittest

import gpu
import gpu_cost


class GpuCostTests(unittest.TestCase):
    def test_bad_calibration_and_metadata(self):
        for value in (-1, float("nan"), float("inf"), 0):
            coefficients = dict.fromkeys(gpu_cost.TERMS, 0.0) | {"launches": value}
            with self.assertRaises(ValueError):
                gpu_cost.validate(coefficients)


class GpuOracleTests(unittest.TestCase):
    def rows(self):
        rows = []
        for source in ("a", "b", "c"):
            for candidate, size, time in (("small", 100, 1000), ("fast", 120, 800)):
                rows.append(dict(name=source + candidate, input_sha256=source,
                                 stream_sha256=source + candidate, bytes=size, raw_bytes=1000,
                                 work=dict.fromkeys(gpu_cost.TERMS, 0) | {"read_bytes": time},
                                 alias=None, screen_ns=[time, time], replay_ns=[time, time], encode_ns=[100]))
        return rows

    def test_prediction_ties_do_not_change_measured_oracle(self):
        pool = [self.rows()[0] | dict(name=name, bytes=size, stream_sha256=name,
                work=dict.fromkeys(gpu_cost.TERMS, 0) | {"read_bytes": cost},
                screen_ns=[cost, cost])
                for name, size, cost in [("fast", 110, 100), ("compact", 105, 101),
                                         ("outside", 100, 102), ("oversized", 111, 10)]]
        coefficients = dict.fromkeys(gpu_cost.TERMS, 0) | {"read_bytes": 1}
        self.assertEqual(gpu.picks(pool, coefficients)["a"]["10"]["name"], "compact")
        self.assertEqual(gpu.picks(pool)["a"]["10"]["name"], "fast")
        self.assertEqual(gpu.compact_index([0, 0, 1], pool), 1)

    def test_budget_limit_and_replay_does_not_select(self):
        rows = self.rows()
        frozen = gpu.picks(rows)
        self.assertEqual(frozen["a"]["5"]["name"], "asmall")
        self.assertEqual(frozen["a"]["20"]["name"], "afast")
        before = gpu_cost.fit(rows)
        rows[1]["replay_ns"] = [10000, 10000]
        self.assertEqual(gpu.picks(rows), frozen)
        self.assertEqual(gpu_cost.fit(rows), before)
        report = gpu.report(rows, frozen)
        self.assertEqual(report["tiers"]["a"]["20"]["replay_ns"], 10000)
        self.assertAlmostEqual(report["tiers"]["a"]["20"]["replay_GBs"], 0.1)
        self.assertEqual(set(report["leave_input_out"]), {"a", "b", "c"})

    def test_smallest_at_target_never_reselects_on_replay(self):
        rows = self.rows()
        rows[1]["replay_ns"] = [2000, 2000]
        self.assertIsNone(gpu.report(rows)["smallest_at_target"]["a"])
        chosen = gpu.report(rows, target_gbs=1.25)["smallest_at_target"]["a"]
        self.assertEqual(chosen["name"], "afast")
        self.assertEqual(chosen["overhead_pct"], 20)
        self.assertEqual(chosen["replay_GBs"], 0.5)
        self.assertEqual(gpu.report(rows, target_gbs=1)["smallest_at_target"]["a"]["bytes"], 100)
        for bad in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                gpu.report(rows, target_gbs=bad)

    def test_size_floor_includes_other_encoders_and_reports_model_bytes(self):
        rows = self.rows()
        for row in rows:
            row["name"] += "/pha" if row["bytes"] == 100 else "/ph"
            if row["bytes"] == 120:
                row["bytes"] = 110
        report = gpu.report(rows)
        self.assertEqual(report["smallest"]["a"]["bytes"], 100)
        tiers = report["tiers"]["a"]
        self.assertEqual(tiers["5"]["bytes"], 100)
        self.assertEqual(tiers["10"]["bytes"], 110)
        self.assertEqual(tiers["10"]["overhead_pct"], 10)
        self.assertEqual(tiers["10"]["model_replay"]["overhead_pct"], 10)

    def test_shortlist_respects_limit_and_ignores_timing(self):
        rows = [self.rows()[0] | dict(name=name, bytes=size, stream_sha256=name,
                work=dict.fromkeys(gpu_cost.TERMS, 0) | {"read_bytes": cost})
                for name, size, cost in [
                    ("pha-base", 100, 12), ("ph-d1-s4", 105, 2),
                    ("pha-d1-s8", 105, 3), ("ph-d2-s4", 103, 4), ("ph-d0-s1", 106, 1),
                ]]
        coefficients = dict.fromkeys(gpu_cost.TERMS, 0) | {"read_bytes": 1}
        names = [r["name"] for r in gpu.shortlist(rows, coefficients, 105)]
        self.assertEqual(names, ["pha-base", "ph-d1-s4", "ph-d2-s4"])
        rows[2].update(screen_ns=[0.1, 0.1], replay_ns=[0.1, 0.1])
        self.assertEqual(names, [r["name"] for r in gpu.shortlist(rows, coefficients, 105)])

    def test_candidate_names_and_aliases_are_local_to_each_input(self):
        rows = self.rows()
        for row in rows:
            row["name"] = row["name"][1:]
        # The same alias can precede its canonical row in each run.
        rows = [dict(row, name="base", alias="small") for row in rows[::2]] + rows
        report = gpu.report(rows)
        for source in ("a", "b", "c"):
            self.assertEqual(report["smallest"][source]["distinct_streams"], 2)
            self.assertEqual(report["tiers"][source]["0"]["stream_sha256"], source + "small")
        with self.assertRaisesRegex(ValueError, "duplicate GPU candidate name"):
            gpu.validate_rows(rows + [rows[0]])
        rows[3]["name"] = "other"
        with self.assertRaisesRegex(ValueError, "invalid stream alias"):
            gpu.validate_rows(rows)

    def test_aliases_share_reader_pool(self):
        rows = self.rows()
        alias = copy.deepcopy(rows[0])
        alias.update(name="same-stream-different-encoder", alias=rows[0]["name"])
        rows.append(alias)
        self.assertEqual(len(gpu.groups(rows)["a"]), 2)
        gpu.validate_rows(rows)
        for field, value in (("stream_sha256", "different"), ("raw_bytes", 999),
                             ("work", alias["work"] | {"launches": 100})):
            previous = alias[field]
            alias[field] = value
            with self.assertRaises(ValueError):
                gpu.validate_rows(rows)
            alias[field] = previous
        rows[0]["alias"] = alias["name"]
        with self.assertRaises(ValueError):
            gpu.validate_rows(rows)

    def test_refuse_unpaired_rounds_and_modified_frozen_pick(self):
        rows = self.rows()
        frozen = gpu.picks(rows)
        frozen["a"]["0"]["name"] = "afast"
        with self.assertRaises(ValueError):
            gpu.report(rows, frozen)
        rows[0]["replay_ns"].append(1000)
        with self.assertRaises(ValueError):
            gpu.validate_rows(rows)

    def test_legacy_runs_validate_before_adding_ten_percent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            identity = dict(schema=1, work_profile="byte-logical-v1", family="ph",
                            boundary=gpu_cost.BOUNDARY, device_uuid=[1] * 16,
                            input_sha256="a", raw_bytes=1000, rounds=4)
            (path / "identity.json").write_text(json.dumps(identity))
            rows = self.rows()[:2]
            for row in rows:
                row.update(mode="ph", stream_file=row["name"])
                row["work"] = {k: row["work"][k] for k in gpu_cost.LEGACY_TERMS}
                wire = path / row["name"]
                wire.write_bytes(bytes(row["bytes"]))
                row["stream_sha256"] = gpu.digest(wire)
            (path / "rows.json").write_text(json.dumps(rows))
            frozen = gpu.picks(rows, tiers=gpu.LEGACY_TIERS)
            (path / "frozen.json").write_text(json.dumps(frozen))
            loaded, choices, _ = gpu.load_runs([path])
            self.assertEqual(loaded[0]["work"]["merge_values"], 0)
            self.assertEqual(choices["a"]["10"]["name"], "asmall")
            frozen["a"]["5"]["name"] = "afast"
            (path / "frozen.json").write_text(json.dumps(frozen))
            with self.assertRaises(ValueError):
                gpu.load_runs([path])

    def test_pool_rejects_incompatible_identity_and_duplicate_input(self):
        identity = dict(schema=gpu.SCHEMA, boundary=gpu_cost.BOUNDARY, gpu="GPU", device_uuid=[1]*16, raw_bytes=1000, binary_sha256="build",
                        work_profile="byte-logical-v2", kernel="specialized", codec="pivco-bytes",
                        family="ph", framing="cached-host-plan", rounds=4, repeats=20)
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for source in ("a", "b"):
                path = Path(directory) / source
                path.mkdir()
                rows = [r for r in self.rows() if r["input_sha256"] == source]
                (path / "identity.json").write_text(json.dumps(identity | {"input_sha256": source}))
                for row in rows:
                    row.update(stream_file=row["name"], mode="ph")
                    wire = path / row["stream_file"]
                    wire.write_bytes(bytes(row["bytes"]))
                    row["stream_sha256"] = gpu.digest(wire)
                (path / "rows.json").write_text(json.dumps(rows))
                (path / "frozen.json").write_text(json.dumps(gpu.picks(rows)))
                paths.append(path)
            rows, frozen, loaded = gpu.load_runs(paths)
            self.assertEqual(len(rows), 4)
            self.assertEqual(set(frozen), {"a", "b"})
            with self.assertRaises(ValueError):
                gpu.load_runs(paths + [paths[0]])
            manifest = paths[1] / "identity.json"
            for key in ("kernel", "binary_sha256", "repeats", "gpu", "framing", "codec"):
                incomplete = identity.copy()
                del incomplete[key]
                manifest.write_text(json.dumps(incomplete | {"input_sha256": "b"}))
                with self.assertRaises(ValueError):
                    gpu.load_runs([paths[1]])
            for mismatch in (dict(raw_bytes=1001), dict(device_uuid=[2]*16)):
                manifest.write_text(json.dumps(identity | mismatch | {"input_sha256": "b"}))
                with self.assertRaises(ValueError):
                    gpu.load_runs(paths)
            for key in ("family", "binary_sha256", "gpu", "framing", "work_profile", "kernel"):
                (paths[1] / "identity.json").write_text(json.dumps(identity | {key: "different", "input_sha256": "b"}))
                with self.assertRaises(ValueError):
                    gpu.load_runs(paths)

if __name__ == "__main__":
    unittest.main()
