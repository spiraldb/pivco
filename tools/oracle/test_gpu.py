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

    def test_pool_rejects_incompatible_identity_and_duplicate_input(self):
        identity = dict(schema=1, boundary=gpu_cost.BOUNDARY, gpu="GPU", device_uuid=[1]*16, raw_bytes=1000, binary_sha256="build",
                        work_profile="byte-logical-v1", kernel="specialized", codec="pivco-bytes",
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
