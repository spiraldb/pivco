# SPDX-License-Identifier: Apache-2.0
"""GPU resident graph observation schema."""

LEGACY_TERMS = ("launches", "read_bytes", "write_bytes", "scan_values", "lookup_values", "entropy_bytes")
TERMS = LEGACY_TERMS + ("copy_values", "vertical_values", "merge_values", "third_level_values", "deeper_values")
BOUNDARY = "gpu-resident-graph"
