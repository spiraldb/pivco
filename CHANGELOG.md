# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0-unstable.7](https://github.com/spiraldb/pivco/compare/pivco-v0.1.0-unstable.6...pivco-v0.1.0-unstable.7) - 2026-12-16

### Added

- *(bytes)* support vertical flat packing on split byte streams ([#200](https://github.com/spiraldb/pivco/pull/200))
- *(bytes)* [**breaking**] separate the block directory, node headers and bodies ([#194](https://github.com/spiraldb/pivco/pull/194))

### Other

- *(bytes)* keep flat packing decisions inside tree fitting ([#203](https://github.com/spiraldb/pivco/pull/203))
- explain the SIMD tradeoff in vertical flat packing ([#202](https://github.com/spiraldb/pivco/pull/202))

## [0.1.0-unstable.6](https://github.com/spiraldb/pivco/compare/pivco-v0.1.0-unstable.5...pivco-v0.1.0-unstable.6) - 2026-12-15

### Other

- *(encode)* write raw two-leaf bitmaps directly into PH frames ([#188](https://github.com/spiraldb/pivco/pull/188))
- *(bytes)* skip segment planning for one or two symbols ([#187](https://github.com/spiraldb/pivco/pull/187))
- *(neon)* reduce verified Boolean histograms in registers ([#164](https://github.com/spiraldb/pivco/pull/164))
- *(decode)* expand sparse leaf pairs directly into the output ([#189](https://github.com/spiraldb/pivco/pull/189))
- Use byte-column terminology in Pivco benchmarks and release history ([#190](https://github.com/spiraldb/pivco/pull/190))

## [0.1.0-unstable.5](https://github.com/spiraldb/pivco/compare/pivco-v0.1.0-unstable.4...pivco-v0.1.0-unstable.5) - 2026-12-15

### Added

- *(bytes,joint)* add opt-in ByteOptions::fast() and JointEffort::Fast ([#160](https://github.com/spiraldb/pivco/pull/160))

### Fixed

- *(simd)* use the byte-rANS fallback label on scalar targets ([#175](https://github.com/spiraldb/pivco/pull/175))
- *(bench)* report Rust speedups directly against base ([#170](https://github.com/spiraldb/pivco/pull/170))
- *(simd)* avoid unreachable-code warning in decode_byte_rans on wasm32 ([#172](https://github.com/spiraldb/pivco/pull/172))

### Other

- allocate decode scratch on demand and skip single-node tail copies ([#185](https://github.com/spiraldb/pivco/pull/185))
- track shallow D3 array decoding in CodSpeed and Actions ([#184](https://github.com/spiraldb/pivco/pull/184))
- *(neon)* speed up byte lookups and simplify subtree skipping ([#182](https://github.com/spiraldb/pivco/pull/182))
- [**breaking**] remove the legacy numeric codec and its public API ([#181](https://github.com/spiraldb/pivco/pull/181))
- *(bench)* add bytes-bool suite (sparse/skewed) and geomean summary to bench/all ([#179](https://github.com/spiraldb/pivco/pull/179))
- use OIDC trusted publishing for crates.io ([#178](https://github.com/spiraldb/pivco/pull/178))
- *(x86)* encode three-symbol bitmaps directly from source bytes ([#152](https://github.com/spiraldb/pivco/pull/152))
- split SIMD backends into domain submodules, simplify core codecs, and migrate randomized tests to Hegel ([#167](https://github.com/spiraldb/pivco/pull/167))

## [0.1.0-unstable.4](https://github.com/spiraldb/pivco/compare/pivco-v0.1.0-unstable.3...pivco-v0.1.0-unstable.4) - 2026-12-09

### Added

- *(bytes)* add zero-alloc EncodedBytes::serialized_len ([#155](https://github.com/spiraldb/pivco/pull/155))

### Other

- *(simd)* speed up legacy numeric decoding on NEON and AVX2 ([#142](https://github.com/spiraldb/pivco/pull/142))
- *(x86)* reduce verified Boolean histograms with AVX2 SAD ([#162](https://github.com/spiraldb/pivco/pull/162))
- *(avx512)* peel constant histogram tails before allocating scratch ([#153](https://github.com/spiraldb/pivco/pull/153))
- *(neon)* shorten byte-rANS decode dependencies with 16-state halves ([#156](https://github.com/spiraldb/pivco/pull/156))
- *(neon)* streamline NEON DP row sweep masks ([#157](https://github.com/spiraldb/pivco/pull/157))
- *(simd,joint)* add triangular slot DP layout and packed AVX2 traceback ([#145](https://github.com/spiraldb/pivco/pull/145))

## [0.1.0-unstable.3](https://github.com/spiraldb/pivco/compare/pivco-v0.1.0-unstable.2...pivco-v0.1.0-unstable.3) - 2026-12-09

### Added

- *(bytes,joint)* shallow fast modes (ShallowDepth D0..=D3) and adaptive TreeCache ([#111](https://github.com/spiraldb/pivco/pull/111))

### Other

- *(simd)* add register-resident x86 slot DP sweeps (AVX2 & AVX-512) ([#139](https://github.com/spiraldb/pivco/pull/139))
- *(x86)* optimize AVX2 and AVX-512 decode merges and flat unpacking ([#140](https://github.com/spiraldb/pivco/pull/140))
- *(agents)* add PR hygiene guidelines and document bench/all label ([#149](https://github.com/spiraldb/pivco/pull/149))
- *(neon)* pipeline four 64B vector-vector merge groups in decode ([#146](https://github.com/spiraldb/pivco/pull/146))
- *(x86)* fused mapped root partition and SIMD direct PH body compaction ([#141](https://github.com/spiraldb/pivco/pull/141))
- *(simd)* add zero-extra-bits fast paths across NEON, AVX2, and AVX-512 ([#138](https://github.com/spiraldb/pivco/pull/138))
- *(aarch64,joint)* NEON cmtst merge, 4-stripe ARM64 histogram, bool decode_node, hoisted DP coeff ([#136](https://github.com/spiraldb/pivco/pull/136))
- *(x86_512)* reusable-scratch AVX-512 CSA histogram ([#129](https://github.com/spiraldb/pivco/pull/129))
- *(bench)* add the bench/all end-to-end workflow ([#132](https://github.com/spiraldb/pivco/pull/132))
- *(x86_512)* 64-wide AVX-512 flat packers (D=2..8), unmasked LUT loop, and mask_compress ([#125](https://github.com/spiraldb/pivco/pull/125))
- *(bench)* omit vs-C and w10% columns for Rust-only shallow-* modes ([#130](https://github.com/spiraldb/pivco/pull/130))
- *(encode)* radix-sort Huffman builder, uninit inline vecs, and O(1) Flat(8)/slot-DP shortcuts ([#116](https://github.com/spiraldb/pivco/pull/116))
- *(decode)* direct DFS decode, unchecked NEON merges, and cold-split error paths ([#124](https://github.com/spiraldb/pivco/pull/124))
- *(tree,bytes)* iterative decode-only tree parser and fast unvisited-tree validation ([#126](https://github.com/spiraldb/pivco/pull/126))
- *(bench)* add worst-10% (w10%) vs C columns to vs-c report ([#122](https://github.com/spiraldb/pivco/pull/122))
- *(bench,bytes)* make vs-c report honest and match 128 KiB macOS segments ([#121](https://github.com/spiraldb/pivco/pull/121))
- *(joint)* speed up legacy numeric encoding and D3 tree planning ([#112](https://github.com/spiraldb/pivco/pull/112))
- *(x86)* optimize AVX2 text decode (rANS, 4x32B merges, flat d3..d7, popcnt) ([#115](https://github.com/spiraldb/pivco/pull/115))

## [0.1.0-unstable.2](https://github.com/spiraldb/pivco/compare/pivco-v0.1.0-unstable.1...pivco-v0.1.0-unstable.2) - 2026-12-07

### Other

- *(encode)* stratified segment sampling, SIMD unseen scan, and fast entropy_bits ([#110](https://github.com/spiraldb/pivco/pull/110))
- align byte container header (24 B) and block_offsets/payload (4 B) with u32 features ([#92](https://github.com/spiraldb/pivco/pull/92))
- *(simd)* add 32-lane AVX2 static byte-rANS bitmap encoder ([#100](https://github.com/spiraldb/pivco/pull/100))
- fix encode_with_tree validation, cut 336 KiB rANS bloat, unify node framing, and remove dead code ([#114](https://github.com/spiraldb/pivco/pull/114))
- *(neon)* register-resident dp_sweep (ng=5..=9), 8-wide jcap>=36 sweep, and unrolled dp_double ([#101](https://github.com/spiraldb/pivco/pull/101))
- *(bench)* show compressed byte sizes and size-vs-base delta in vs-c report ([#113](https://github.com/spiraldb/pivco/pull/113))
- *(simd)* add AVX2 dp_sweep/dp_double and general NEON dp_sweep for jcap >= 36 ([#95](https://github.com/spiraldb/pivco/pull/95))
- Keep decode plan stack and bitmap scratch on the stack ([#85](https://github.com/spiraldb/pivco/pull/85))
- Speed up AVX2 flat unpacking and constant-side merges ([#104](https://github.com/spiraldb/pivco/pull/104))
- Speed up legacy wide-value decoding on AVX2 ([#99](https://github.com/spiraldb/pivco/pull/99))
- Write root-only spine predicate bitmaps directly into PackedBits ([#89](https://github.com/spiraldb/pivco/pull/89))
- Skip unused tree tables and scratch buffer on decode ([#84](https://github.com/spiraldb/pivco/pull/84))
- Speed up AVX2 rank partitioning with 32-byte compare and p16rev ([#105](https://github.com/spiraldb/pivco/pull/105))
- Speed up byte-rANS bitmap decoding on AVX2 ([#91](https://github.com/spiraldb/pivco/pull/91))
- *(neon)* restore software pipeline in merge_vec_vec_neon and merge_cst_side_neon ([#106](https://github.com/spiraldb/pivco/pull/106))
- Speed up AVX2 D=7 flat code packing ([#94](https://github.com/spiraldb/pivco/pull/94))
- Speed up NEON 2-leaf merges without GPR-to-SIMD moves ([#90](https://github.com/spiraldb/pivco/pull/90))
