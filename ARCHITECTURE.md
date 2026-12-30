# Extending Pivco

Start with the [public API](PUBLIC_API.md). Applications choose a `Strategy` and
an output representation. Both representations use the same tree planner and
block encoder. A decoder needs only the encoded data.

| Change | Where to implement it | Contract |
| --- | --- | --- |
| Preset | [strategy.rs](src/strategy.rs) | Lower an objective to `ByteOptions` and an optional search once per request. |
| Candidate family | [budget.rs](src/budget.rs) | Enumerate distinct options, preserving format limits and the requested bitmap family. |
| Selection objective | [search.rs](src/search.rs) | Keep or discard actual trial outputs. `Trial` supplies size and a borrowed view for scoring. |
| Hardware cost estimates | [cost](src/cost) | Score a tree and histogram for a `Target`. Keep throughput estimates separate from wire compatibility. |
| Segmentation or sampling | [bytes/plan.rs](src/bytes/plan.rs) | Map blocks to trees and optionally flag segments for raw storage. A reusable fit requests a single tree. |
| Tree construction | [tree.rs](src/tree.rs), [joint.rs](src/joint.rs) | Produce bounded code lengths, ranks and node layouts. Preserve the ordered-tree invariant for range predicates. |
| Fitted state | [compression_tree.rs](src/compression_tree.rs) | Retain the immutable tree and bitmap policy. The caller owns its lifetime. |
| Scratch and retries | [compressor.rs](src/compressor.rs), [cache example](examples/support/tree_cache.rs) | A compressor owns scratch. The caller chooses which trees to try and when to refit. Failed appends preserve the prefix. |
| Output storage | [bytes/mod.rs](src/bytes/mod.rs) | `ByteParts` owns buffers. `EncodedBytes` maintains their invariants and lends a `BytesView`. |
| Container framing | [bytes/container.rs](src/bytes/container.rs) | Encode and parse the header, tree section, padding and paired offsets. Direct writes and owned serialization share `write_prefix`. |
| Wire compatibility | [format.rs](src/format.rs), [wire.rs](src/wire.rs) | Assign versions, feature bits, opcodes and markers. Validate at the boundary before consuming a stream or block. |
| Block encoding | [codec](src/codec), [bitmap_rans.rs](src/bitmap_rans.rs) | Interpret node headers, bitmap payloads and flat subtrees. A raw block bypasses node decoding. |
| CPU implementations | [simd](src/simd), [vertical.rs](src/vertical.rs) | Implement the same byte layout and results on each CPU backend. |
| Reads and predicates | [bytes/view.rs](src/bytes/view.rs) | Implement point, range and predicate access on borrowed, potentially sliced buffers. Handle raw blocks and changes of tree. |
| Device decoding | [gpu](src/gpu), [Metal](pivco-metal), [CUDA](pivco-cuda) | Build host plans from views. Device crates own staging, execution and device-specific errors. |
| Inspection and offline experiments | [inspect.rs](src/inspect.rs), [candidates.rs](src/candidates.rs), [oracle](tools/oracle) | Trace the shared parser or evaluate alternative encodings outside the ordinary encode path. |
| Failures | [error.rs](src/error.rs) | Return an existing typed variant where its meaning fits. A new variant breaks downstream exhaustive matches. |

## Adding a strategy

For a preset, add a `Strategy` variant and a `Strategy::plan` arm. For a new
search objective, also define its retention and scoring rules in `Search`.
Keep the requested version ceiling and honor the single-tree constraint when
fitting. Add the variant to [the strategy tests](tests/strategy.rs) and test its
objective separately from round trips. Compare real encode time, size and decode
time with the [benchmark suite](BENCHMARKING.md).

A runtime strategy is resolved before block encoding. A constant preset can
inline to the same encoder call as explicit options. The search uses generic
`Trial` and `FnMut` parameters, so each representation gets a statically
dispatched implementation. Search strategies still pay for candidate encodes
and retention. The ordinary path has no cache, trial allocation or strategy
callback in its block loop.

## Adding a format

A columnar host with different alignment or placement can consume
`EncodedBytes::into_parts` and reconstruct a checked `BytesView::try_new`.
For another standalone envelope around the same payload, isolate its reader and
writer like `bytes/container.rs` and reuse the block representation. Only add
a new block codec when the payload itself changes.

For a wire extension, follow [FORMAT.md](FORMAT.md). Register its version and
reserved values, gate writers, and reject unsupported streams before use.
Exercise direct and owned serialization, malformed inputs, sliced views, and
existing golden fixtures. Preserve byte identity when only changing kernels.
