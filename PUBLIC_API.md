# Pivco public functions and methods

This index covers free functions and inherent public methods in the Rust crate
with all features enabled. It omits standard trait implementations, constants,
fields and enum variants. Use `cargo doc -p pivco --all-features --no-deps --open`
for signatures. See the [examples](README.md) and [module guide](ARCHITECTURE.md).

## `pivco`

| Owner | Functions and methods |
| --- | --- |
| Module | `decompress`, `compress`, `decode_symbol_at`, `decompress_bytes_into`, `decompressed_len`, `accumulate_histogram`, `histogram` |
| `BitmapMarker` | `from_byte`, `to_byte`, `since` |
| `ByteDecoder` | `new`, `for_tree`, `for_container`, `decompress_into`, `decode_block`, `decode_block_slice` |
| `ByteParts` | `try_view` |
| `BytesView` | `block_offsets`, `compressed_bytes`, `try_new`, `parse`, `len`, `is_empty`, `num_blocks`, `tree`, `trees`, `block_tree`, `block_trees_le`, `block_offsets_le`, `version`, `headers`, `bodies`, `block_len`, `block_is_raw`, `block`, `slice_blocks`, `decode`, `decode_into`, `decode_into_with_workspace`, `decode_range`, `decode_range_into`, `get`, `evaluate_predicate`, `evaluate_predicate_into` |
| `CompressionTree` | `fit`, `covers`, `is_order_preserving`, `version`, `compress`, `compress_into` |
| `Compressor` | `new`, `with_max_version`, `compress`, `compress_into`, `fit_tree`, `compress_and_fit`, `compress_with_tree_into` |
| `ContainerHeader` | `parse`, `to_bytes` |
| `DecodeWorkspace` | `empty`, `for_tree`, `allocated_bytes` |
| `EncodedBytes` | `encode_with_options`, `encode_with_tree`, `into_parts`, `version`, `as_view`, `len`, `is_empty`, `serialized_len`, `to_bytes`, `from_bytes`, `encode`, `encode_in` |
| `FormatFeatures` | `bits`, `from_bits`, `from_bits_for_bytes`, `is_empty`, `contains`, `since` |
| `FormatVersion` | `from_byte`, `to_byte`, `tree_opcodes`, `bitmap_markers`, `features` |
| `PivcoTree` | `from_histogram`, `from_histogram_with_options`, `from_code_lens`, `max_internal_depth`, `internal_node_count`, `flat_node_count`, `flat_leaf_count`, `is_order_preserving`, `version`, `sym_to_rank`, `rank_of`, `rank_to_sym`, `code_lens`, `single_symbol`, `to_bytes`, `from_bytes`, `from_bytes_bounded`, `parse_into` |
| `SizeBudget` | `percent`, `limit` |
| `TreeOpcode` | `from_byte`, `to_byte`, `since` |

## `pivco::advanced`

| Owner | Functions and methods |
| --- | --- |
| Module | `compress_bytes_budgeted`, `compress_bytes_budgeted_into`, `compress_bytes`, `compress_bytes_into`, `estimate_byte_compressed_bits`, `joint_optimize_lengths` |
| `ByteEncoder` | `new`, `with_capacity`, `compress_into`, `fit_tree`, `compress_with_tree_into`, `encode_block` |
| `ByteOptions` | `tree_mode`, `pha_enabled`, `joint_effort`, `ph`, `pha`, `fast`, `op_ph`, `op_pha`, `with_pha`, `with_tree_mode`, `with_allow_flat`, `with_segment_blocks`, `with_max_depth`, `with_joint_effort`, `with_sampled_histograms`, `with_version` |
| `JointEffort` | `is_shallow_flat` |

## `pivco::candidates`

Requires the `candidates` feature.

| Owner | Functions and methods |
| --- | --- |
| Module | `compression_layouts`, `build` |
| `Candidate` | `encode` |

## `pivco::cost`

| Owner | Functions and methods |
| --- | --- |
| `Estimate` | `bytes`, `encode_ns`, `decode_ns` |
| `Model` | `new`, `with_scales`, `estimate` |
| `Target` | `detect` |

## `pivco::gpu`

Requires the `gpu` feature.

| Owner | Functions and methods |
| --- | --- |
| Module | `rans_tables` |
| `DecodePlan` | `new`, `batch` |
| `Node` | `is_split`, `has_leaf_children`, `vertical_len` |
| `Tile` | `run` |

## `pivco::gpu::cost`

Requires the `gpu-cost` feature.

| Owner | Functions and methods |
| --- | --- |
| `Model` | `new`, `coefficients`, `decode_ns` |

## `pivco::inspect`

| Owner | Functions and methods |
| --- | --- |
| Module | `tree_nodes`, `inspect_bytes`, `inspect_bytes_limited` |

## `pivco::cost::oracle`

The `oracle` feature also exposes three hidden tooling functions
`select_backend`, `raw_decode_ns` and `search`.
