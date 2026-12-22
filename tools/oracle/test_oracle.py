# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import oracle


def row(name, size, screen, confirm):
    return dict(
        tree=name,
        names=[name],
        bytes=size,
        screen_ns=screen,
        confirm_ns=confirm,
        times=[screen, screen, confirm, confirm],
    )


class OracleTests(unittest.TestCase):
    def test_symlinks_preserve_column_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            link = Path(tmp) / "column"
            blob = Path(tmp) / "blob"
            blob.write_bytes(b"abc")
            link.symlink_to(blob)
            self.assertEqual(list(oracle.inputs(argparse.Namespace(inputs=[link]))), [link])

    def test_default_backend_follows_the_worker(self):
        help_text = (
            "      --backend <backend>    SIMD cost profile [default: avx512] "
            "[possible values: neon, avx2, avx512]\n"
        )
        self.assertEqual(oracle.default_backend(help_text), "avx512")
        wrapped = help_text.replace("    SIMD", "\n          SIMD")
        self.assertEqual(oracle.default_backend(wrapped), "avx512")
        narrow = (
            "      --backend <backend>\n          SIMD cost profile\n"
            "          [default:\n          avx2]\n"
        )
        self.assertEqual(oracle.default_backend(narrow), "avx2")
        with self.assertRaises(RuntimeError):
            oracle.default_backend("      --mode <mode>    [default: pha]\n")

    def test_default_backend_stops_at_next_option(self):
        for flag in ("--other", "-o, --other"):
            with self.subTest(flag=flag), self.assertRaises(RuntimeError):
                oracle.default_backend(
                    f"      --backend <backend>\n      {flag} <other> [default: neon]\n"
                )

    def test_holdout_never_selects_winner(self):
        rows = [
            row("fast", 110, 11, 10),
            row("exact", 100, 12, 12),
            row("picked", 105, 9, 15),
            row("too_big", 111, 2, 1),
        ]
        targets = oracle.select_targets(rows)
        self.assertEqual(targets["fast"], dict(tree="picked", cap=110))
        self.assertEqual(targets["exact"], dict(tree="exact", cap=100))
        self.assertEqual(targets["plus_500bp"], dict(tree="picked", cap=105))
        self.assertEqual(targets["speed"]["tree"], "too_big")
        self.assertAlmostEqual(
            oracle.describe(rows, targets)["fast"]["target_speedup"], 10 / 15
        )
        rows[0]["bytes"] = 104
        self.assertFalse(oracle.describe(rows, targets)["fast"]["fits"])

    def test_search_depends_on_hardware_code_model_and_input(self):
        case = dict(sha256="input", block=16384, backend="avx512", mode="ph")
        system = dict(cpu="A", worker="a", sources="b", driver="c", rustc="d")
        key = oracle.search_key(case, system, "frequency", "full")
        for value in (case, system):
            for field in value:
                with patch.dict(value, {field: "different"}):
                    self.assertNotEqual(
                        key, oracle.search_key(case, system, "frequency", "full")
                    )
        self.assertNotEqual(key, oracle.search_key(case, system, "natural", "full"))
        self.assertNotEqual(
            key, oracle.search_key(case, system, "frequency", "horizontal")
        )

    def test_sample_orders_extremes_and_duplicates(self):
        points = [
            dict(order=order, policy="full", tree=t)
            for order in ("A", "B")
            for t in (order, "shared", order + "last")
        ]
        self.assertEqual(list(oracle.sample(points, 4)), ["A", "B", "Alast", "Blast"])
        self.assertEqual(len(oracle.sample(points, 0)), 5)

    def test_cached_search_avoids_only_the_solver(self):
        def run(worker, settings, phase, output):
            row = dict(
                order="natural",
                layout="full",
                bytes=512,
                decode_ns=10,
                model_bytes=512,
                model_decode_ns=10,
                tree="0001",
            )
            output.write_text(json.dumps(row) + "\n")

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(oracle, "invoke", side_effect=run) as call,
        ):
            rows = oracle.frontier(None, {}, Path(tmp))
            self.assertEqual(oracle.frontier(None, {}, Path(tmp)), rows)
            call.assert_called_once()

    def test_replay_and_refresh_after_kernel_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "column"
            source.write_bytes(b"abc")
            args = argparse.Namespace(
                mode="pha",
                backend="neon",
                orders="natural",
                variants="full",
                store=root,
                pin=root / "pins",
                against=None,
                limit=32,
                rounds=4,
                action="search",
            )
            first = [
                row("fast", 100, 10, 10),
                row("exact", 100, 9, 9),
                row("old", 100, 5, 5),
            ]
            second = [
                row("fast", 100, 10, 10),
                row("exact", 100, 9, 9),
                row("old", 101, 20, 20),
            ]
            new = dict(order="natural", policy="full", tree="new")
            with (
                patch.object(oracle, "frontier", return_value=[new]) as solve,
                patch.object(
                    oracle,
                    "measure",
                    side_effect=[first, second, second + [row("new", 99, 6, 6)]],
                ) as time,
                patch("builtins.print"),
            ):

                def evaluate(kernel, run):
                    return oracle.evaluate(
                        args, None, dict(worker=kernel), source, 16384, root / run
                    )

                evaluate("v1", "original")
                pin = next(args.pin.glob("*.json"))
                before = pin.read_bytes()
                args.against, args.pin = args.pin, None
                args.action = "check"
                check = evaluate("v2", "checked")
                self.assertEqual(solve.call_count, 1)
                self.assertEqual(time.call_args.args[2], {"old": "pinned"})
                self.assertEqual(check["state"], "replay+historical")
                self.assertEqual(check["summary"]["fast"]["target_speedup"], 0.5)
                self.assertFalse(check["summary"]["plus_0bp"]["fits"])
                self.assertEqual(check["summary"]["plus_0bp"]["cap"], 100)
                args.action = "refresh"
                update = evaluate("v2", "refreshed")
                self.assertEqual(set(time.call_args.args[2]), {"old", "new"})
                self.assertEqual(update["prior"]["changed"], ["worker"])
                self.assertEqual(update["prior"]["summary"], check["summary"])
                self.assertEqual(update["targets"]["fast"]["tree"], "new")
                self.assertEqual(solve.call_count, 2)
                self.assertNotEqual(
                    solve.call_args_list[0].args[2], solve.call_args.args[2]
                )
                with self.assertRaises(FileExistsError):
                    oracle.write_new(pin, update)
                self.assertEqual(pin.read_bytes(), before)
                source.write_bytes(b"abc!")
                with self.assertRaises(ValueError):
                    evaluate("v2", "mismatch")


if __name__ == "__main__":
    unittest.main()
