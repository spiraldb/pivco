#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Calibrate GPU resident-graph work; keys match pivco::gpu::cost::Coefficients.

Logical traffic and operation predictors are fitted together using complete checked
GPU decode timings. They are not hardware peak rates or per-CPU-op multipliers.
"""
import math
from statistics import median

LEGACY_TERMS = ("launches", "read_bytes", "write_bytes", "scan_values", "lookup_values", "entropy_bytes")
TERMS = LEGACY_TERMS + ("copy_values", "vertical_values", "merge_values", "third_level_values", "deeper_values")
BOUNDARY = "gpu-resident-graph"


def validate(coefficients):
    if set(coefficients) != set(TERMS):
        raise ValueError("GPU coefficient names differ")
    if not all(math.isfinite(v) and v >= 0 for v in coefficients.values()) or not any(coefficients.values()):
        raise ValueError("GPU coefficients must be finite, nonnegative, and not all zero")
    return coefficients


def predict(coefficients, work):
    validate(coefficients)
    return sum(coefficients[t] * work[t] for t in TERMS)


def fit(rows):
    """Nonnegative relative-error least squares, on screening rounds only."""
    from refit import normal_equations, solve

    def sample(row):
        y = median(row["screen_ns"])
        if not math.isfinite(y) or y <= 0:
            raise ValueError("nonpositive GPU screening time")
        return [row["work"][t] for t in TERMS], y

    gram, rhs = normal_equations(len(TERMS), map(sample, rows))
    return validate(solve(gram, rhs, TERMS))
