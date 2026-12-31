# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import oracle
import report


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
    def test_frontier_uses_screening_only_and_breaks_ties_stably(self):
        points = [
            row("slow", 10, 30, 1),
            row("small", 10, 20, 100),
            row("equal_time", 11, 20, 2),
            row("duplicate", 14, 10, 1),
            row("best", 14, 10, 500),
            row("bigger", 16, 12, 1),
        ]
        for order in (points, list(reversed(points))):
            frontier = oracle.pareto(order)
            self.assertEqual([r["tree"] for r in frontier], ["small", "best"])
            for cap in range(10, 17):
                self.assertEqual(oracle.winner(order, cap), oracle.winner(frontier, cap))

    def test_screen_requires_every_tree_and_preserves_hex_case(self):
        def run(worker, settings, phase, output, trees):
            self.assertEqual(phase, "screen")
            self.assertEqual(settings["file"].read_bytes(), b"abc")
            output.write_text(json.dumps(dict(tree="00ab", bytes=42, column_ns=5)))

        with patch.object(oracle, "invoke", side_effect=run):
            self.assertEqual(oracle.screen(None, {}, b"abc", ["00AB"]), {"00AB": (42, 5)})
            with self.assertRaisesRegex(ValueError, "incomplete"):
                oracle.screen(None, {}, b"abc", ["00ab", "00cd"])

    def test_missing_replay_row(self):
        def empty(worker, settings, phase, output, **kwargs):
            output.write_text("")

        with patch.object(oracle, "invoke", side_effect=empty):
            with self.assertRaisesRegex(ValueError, "omitted"):
                oracle.measure(None, {}, {"0001": "prior"}, 4)

    def test_repeated_gain_requires_same_cpu_and_build(self):
        pin = dict(
            case=dict(name="a", block=1024, backend="neon", mode="ph"),
            schema=1,
            system=dict(worker="v1"),
            created="A",
            state="searched",
            targets=dict(fast=dict(tree="0001"), exact=dict(tree="0001")),
        )
        base = dict(row("fast", 100, 12, 12), tree="0000", names=["fast", "exact"])
        pin["measurements"] = [base, dict(row("other", 99, 9, 9), tree="0001")]
        replay = dict(
            pin,
            state="replay",
            prior=dict(created="A"),
            created="B",
            measurements=[base, dict(row("other", 99, 10, 10), tree="0001")],
        )
        result = list(report.with_replay(pin, replay, None))
        self.assertAlmostEqual(result[0]["repeated_gain"], 0.2)
        replay["system"] = dict(worker="v2")
        with self.assertRaises(ValueError):
            list(report.with_replay(pin, replay, None))

    def test_jsonl_export_names_every_field_and_keeps_old_files(self):
        rows = [dict(column="a", block=1024, preset="fast", speedup=1.25, fits=True)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gaps.jsonl"
            report.write_jsonl(path, rows)
            self.assertEqual(
                [json.loads(line) for line in path.read_text().splitlines()], rows
            )
            with self.assertRaises(FileExistsError):
                report.write_jsonl(path, rows)

    def test_shape_includes_layout_and_distinguishes_permutations(self):
        tree = report.shape("0102000102031204050607")
        self.assertTrue(tree.endswith("(H2,V2)"))
        self.assertNotEqual(tree, report.shape("0102010002031204050607"))
        with self.assertRaisesRegex(ValueError, "truncated"):
            report.shape("01")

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
        case = dict(sha256="input", block=32768, backend="avx512", mode="ph")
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
                        args, None, dict(worker=kernel), source, root / run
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
