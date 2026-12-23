# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

import contextlib
import io
import json
import unittest

import refit

MIB = 1 << 20


def row(tree, size, ops, screen, report=None, steps=None, mode="pha", block=32768, build="b1"):
    report = screen if report is None else report
    return dict(
        tree=tree,
        bytes=size,
        ops=ops,
        model_ns=sum(ops.values()),
        times_ns=[screen] * 2 + [report] * 2,
        steps=steps or {"Rans@root[onevec]": dict(ns=1.0)},
        mode=mode,
        backend="avx512",
        block=block,
        build=build,
        input_bytes=400,
        raw_blocks=0,
    )


def planted(scales, specs, size=1000, extra=lambda r: 0.0, **kwargs):
    rows = []
    for i, ops in enumerate(specs):
        r = row(f"t{i}", 100 + i, ops, 0.0, **kwargs)
        y = sum(scales[op] * ns for op, ns in ops.items()) + extra(r)
        r["times_ns"] = [y] * 4
        rows.append(r)
    return rows, size


SPECS = [
    {"TwoVectors": 10.0, "Rans": 5.0, "Copy": 1.0},
    {"TwoVectors": 3.0, "Rans": 9.0, "Copy": 2.0},
    {"TwoVectors": 7.0, "Rans": 1.0, "Copy": 6.0},
    {"TwoVectors": 1.0, "Rans": 4.0, "Copy": 8.0},
]
SCALES = {"TwoVectors": 0.9, "Rans": 1.2, "Copy": 2.4}


class RefitTests(unittest.TestCase):
    def test_groups(self):
        for op, want in [
            ("H2", "H2-6"),
            ("H6", "H2-6"),
            ("H7", "H7+"),
            ("H8", "H7+"),
            ("H4tail", "Htail"),
            ("H3tail(V)", "Htail"),
            ("V3", "V"),
            ("Fused4", "Fused4"),
            ("Block", "other"),
            ("Fill", "other"),
            ("Sparse", "other"),
            ("Tail", "other"),
        ]:
            self.assertEqual(refit.group(op), want, op)

    def test_nnls_recovers_planted_scales(self):
        coef, _ = refit.fit({"c-32768-avx512": planted(SCALES, SPECS)})
        for op, want in SCALES.items():
            self.assertAlmostEqual(coef[op], want, delta=1e-3)
        self.assertEqual(coef["Node"], 0.0)

    def test_nnls_is_nonnegative(self):
        # Rans would need a negative scale in an unconstrained fit.
        rows, size = planted({"TwoVectors": 1.0, "Rans": -0.5, "Copy": 1.0}, SPECS)
        coef, _ = refit.fit({"c-32768-avx512": (rows, size)})
        self.assertEqual(coef["Rans"], 0.0)
        self.assertTrue(all(v >= 0 and v == v and v < float("inf") for v in coef.values()))

    def test_nnls_backtracks_when_a_term_turns_negative(self):
        # Rans enters the active set first; fitting it jointly with Node drives it negative,
        # so the solver must step back and drop it again.
        design = [(3, 5, 5, 7), (5, 4, 1, 7), (2, 3, 4, 8)]
        idx = [refit.TERMS.index(t) for t in ("TwoVectors", "Rans", "Node")]
        n = len(refit.TERMS)
        gram, rhs = [[0.0] * n for _ in range(n)], [0.0] * n
        for *x, y in design:
            for a, i in zip(x, idx):
                rhs[i] += a * y
                for b, j in zip(x, idx):
                    gram[i][j] += a * b
        coef = refit.solve(gram, rhs)
        self.assertEqual(coef["Rans"], 0.0)
        # Least squares on the two remaining terms: 952 / 812 and 796 / 812.
        self.assertAlmostEqual(coef["TwoVectors"], 952 / 812, delta=1e-9)
        self.assertAlmostEqual(coef["Node"], 796 / 812, delta=1e-9)
        self.assertTrue(all(v >= 0 for v in coef.values()))

    def test_within_fit_drops_output_term(self):
        # Output bytes are constant within a column, so they duplicate its free level. Left in,
        # what remains of them after eliminating the level is rounding noise.
        specs = SPECS + [{"TwoVectors": 2.0, "Rans": 2.0, "Copy": 2.0}, {"Rans": 6.0, "Copy": 3.0}]
        columns = {}
        for name, size, level in [("a", 2 * MIB + 12345, 50.0), ("b", 3 * MIB + 777, 500.0)]:
            extra = lambda r, b=level: b + 0.03 * r["bytes"]
            columns[f"{name}-32768-avx512"] = planted(SCALES, specs, size, extra)
        coef, loco = refit.fit(columns, within=True)
        self.assertEqual(coef["output"], 0.0)
        self.assertAlmostEqual(coef["stored"], 0.03, delta=1e-6)
        for op, want in SCALES.items():
            self.assertAlmostEqual(coef[op], want, delta=1e-6)
        self.assertTrue(all(c["output"] == 0.0 for c in loco.values()))

    def test_configs_split_families_and_refuse_mixed_runs(self):
        def run(**kw):
            return [row(t, 100, {"Rans": 1.0}, 1, **kw) for t in ("@base", "t0")]

        runs = {"c-ph": run(mode="ph"), "c-pha": run(), "c16-pha": run(block=16384)}
        got, dropped = refit.configs(runs)
        self.assertEqual(dropped, {})
        self.assertEqual(sorted(got), ["16384-avx512-pha", "32768-avx512-ph", "32768-avx512-pha"])
        self.assertEqual(got["32768-avx512-ph"]["c-ph"][1], 400)
        mixed = {"c": [row("a", 1, {}, 1), row("b", 1, {}, 1, mode="ph")]}
        self.assertRaises(ValueError, refit.configs, mixed)
        builds = {"c": [row("a", 1, {}, 1)], "d": [row("a", 1, {}, 1, build="b2")]}
        self.assertRaises(ValueError, refit.configs, builds)

    def test_validation_must_match(self):
        def groups(**kwargs):
            return refit.configs({"c": planted(SCALES, SPECS, **kwargs)[0]})[0]

        self.assertTrue(groups())
        refit.check_validation(groups(), groups())
        for other in (groups(build="b2"), groups(block=16384)):
            with self.assertRaises(ValueError):
                refit.check_validation(groups(), other)

    def test_scales_name_model_ops_and_clamp(self):
        coef = dict.fromkeys(refit.TERMS, 1.5) | {"Node": 0.0, "Map": 1e-6, "Pair": 5000.0, "stored": 0.03}
        out = refit.scales(coef)
        by_op = {s["op"]: s for s in out["scales"]}
        self.assertEqual(len(by_op), len(out["scales"]))
        self.assertEqual(by_op["Flat(2)"]["decode"], 1.5)
        self.assertEqual(by_op["Vertical(7)"]["decode"], 1.5)
        self.assertEqual(by_op["Tail"]["decode"], 1.5)
        self.assertNotIn("Flat(8)", by_op)
        # A zero coefficient is no evidence, so the op keeps its unscaled time.
        self.assertEqual(by_op["Node"]["decode"], 1.0)
        self.assertEqual(out["unfitted"], ["Node"])
        self.assertEqual(by_op["Map"]["decode"], 1 / refit.MAX_SCALE)
        self.assertEqual(by_op["Pair"]["decode"], refit.MAX_SCALE)
        self.assertEqual(sorted(out["clamped"]), ["Map", "Pair"])
        self.assertTrue(all(s["encode"] == 1.0 for s in out["scales"]))
        self.assertEqual(sorted(out["unmapped"]), ["Htail", "output", "stored"])
        # Every operation the model emits gets exactly one multiplier.
        ops = {"Block", "Node", "Copy", "Fill", "Map", "Pair", "OneVector", "TwoVectors"}
        ops |= {"SparseMerge", "RawBitmap", "Sparse", "Rans", "Fused4", "Tail"}
        ops |= {f"Flat({d})" for d in range(2, 8)} | {f"Vertical({d})" for d in range(2, 8)}
        self.assertEqual(set(by_op), ops)

    def test_traffic_only_above_one_mib(self):
        r = row("a", 50, {"Rans": 1.0}, 1.0)
        self.assertEqual(refit.features(r, MIB)[-2:], [0.0, 0.0])
        self.assertEqual(refit.features(r, MIB + 1)[-2:], [50.0, MIB + 1.0])
        columns = {}
        for name, size in [("a", 2 * MIB), ("b", 3 * MIB)]:
            rows, _ = planted(SCALES, SPECS, extra=lambda r: 0.03 * r["bytes"])
            columns[f"{name}-32768-avx512"] = (rows, size)
        coef, _ = refit.fit(columns)
        self.assertAlmostEqual(coef["stored"], 0.03, delta=1e-6)
        self.assertAlmostEqual(coef["output"], 0.0, delta=1e-9)

    def test_fit_uses_screen_rounds_only(self):
        rows, size = planted(SCALES, SPECS)
        before, _ = refit.fit({"c-32768-avx512": (rows, size)})
        for r in rows:
            r["times_ns"][2:] = [99.0, 1.0]
        after, _ = refit.fit({"c-32768-avx512": (rows, size)})
        self.assertEqual(before, after)

    def test_loco_excludes_held_out_column(self):
        columns = {f"{c}-32768-avx512": planted(SCALES, SPECS) for c in "ab"}
        columns["odd-32768-avx512"] = planted({k: 3 * v for k, v in SCALES.items()}, SPECS)
        _, loco = refit.fit(columns)
        others, _ = refit.fit({k: v for k, v in columns.items() if not k.startswith("odd")})
        for t in refit.TERMS:
            self.assertAlmostEqual(loco["odd-32768-avx512"][t], others[t], delta=1e-6)
        # Columns that keep the outlier in their fit are pulled toward it.
        self.assertTrue(1.05 < loco["a-32768-avx512"]["Copy"] / SCALES["Copy"] < 3)

    def test_within_fit_ignores_column_level(self):
        columns = {}
        for name, level in [("a", 50.0), ("b", 500.0)]:
            columns[f"{name}-32768-avx512"] = planted(SCALES, SPECS, extra=lambda r, b=level: b)
        coef, _ = refit.fit(columns, within=True)
        for op, want in SCALES.items():
            self.assertAlmostEqual(coef[op], want, delta=1e-6)

    def test_regret_uses_cap_and_pairs_with_oracle(self):
        rows = [
            row("small", 100, {"Rans": 3.0}, 9, 9),
            row("fast", 101, {"Rans": 2.0}, 5, 5),
            row("fastest", 102, {"Rans": 1.0}, 1, 1),
        ]
        columns = {"c-32768-avx512": (rows, 400)}
        scores = refit.regret(columns, lambda s, r, n: r["model_ns"], 1)
        self.assertEqual(scores["c-32768-avx512"][:2], (1.0, True))
        rows[1]["ops"], rows[1]["model_ns"] = {"Rans": 9.0}, 9.0
        value, same, best, pick = refit.regret(columns, lambda s, r, n: r["model_ns"], 1)["c-32768-avx512"]
        self.assertEqual((best["tree"], pick["tree"], same), ("fast", "small", False))
        self.assertAlmostEqual(value, 5 / 9)

    def test_largest_control_picks_largest_within_cap(self):
        rows = [row("small", 100, {"Rans": 1.0}, 2), row("big", 104, {"Rans": 9.0}, 1), row("huge", 106, {}, 1)]
        largest = refit.predictors(None, None)["largest"]
        pick = refit.regret({"c-32768-avx512": (rows, 400)}, largest, 5)["c-32768-avx512"][3]
        self.assertEqual(pick["tree"], "big")

    def test_aa_row_is_skipped(self):
        rows, size = planted(SCALES, SPECS)
        base, _ = refit.fit({"c-32768-avx512": (rows, size)})
        copy = row("@aa", 1, {"Copy": 100.0}, 0.001)
        coef, _ = refit.fit({"c-32768-avx512": (rows + [copy], size)})
        self.assertEqual(base, coef)
        scores = refit.regret({"c-32768-avx512": (rows + [copy], size)}, lambda s, r, n: r["model_ns"], 50)
        self.assertNotEqual(scores["c-32768-avx512"][3]["tree"], "@aa")

    def test_streams_with_raw_blocks_are_left_out(self):
        rows, size = planted(SCALES, SPECS)
        base, _ = refit.fit({"c-32768-avx512": (rows, size)})
        raw = row("raw", 99, {"Copy": 1.0}, 50.0) | {"raw_blocks": 1}
        empty = row("all-raw", 98, {}, 50.0) | {"raw_blocks": 2, "model_ns": 0.0}
        coef, _ = refit.fit({"c-32768-avx512": (rows + [raw, empty], size)})
        self.assertEqual(base, coef)
        pick = refit.regret({"c": (rows + [raw, empty], size)}, lambda s, r, n: r["model_ns"], 50)
        self.assertNotIn(pick["c"][3]["tree"], ("raw", "all-raw"))
        # A run with fewer than two fully priced streams has nothing to rank.
        got, dropped = refit.configs({"c": [rows[0], raw, empty]})
        self.assertEqual((got, dropped), ({}, {"32768-avx512-pha": ["c"]}))

    def test_rows_with_float_steps_load(self):
        rows, size = planted(SCALES, SPECS)
        for r in rows:
            r["steps"] = {"Rans @ root[onevec]": 1.5}
        columns = {f"{c}-32768-avx512": (rows, size) for c in "ab"}
        with contextlib.redirect_stdout(io.StringIO()):
            out = refit.report("32768-avx512-pha", columns, validate=columns)
        self.assertEqual(set(out["regret"]), {"unrefit", "refit", "within", "largest"})
        self.assertIn("validate", out)
        self.assertEqual(len(out["scales"]), 26)
        json.dumps(out)


if __name__ == "__main__":
    unittest.main()
