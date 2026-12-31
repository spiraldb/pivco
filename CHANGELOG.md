# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0-unstable.10](https://github.com/spiraldb/pivco/compare/pivco-v0.1.0-unstable.9...pivco-v0.1.0-unstable.10) - 2026-12-31

### Added

- *(bytes)* [**breaking**] let callers fit and reuse compression trees ([#389](https://github.com/spiraldb/pivco/pull/389))
- *(bytes)* [**breaking**] share compression strategies across output types ([#388](https://github.com/spiraldb/pivco/pull/388))
- *(error)* [**breaking**] expose a closed enum for codec failures ([#387](https://github.com/spiraldb/pivco/pull/387))

## [0.1.0-unstable.9](https://github.com/spiraldb/pivco/compare/pivco-v0.1.0-unstable.8...pivco-v0.1.0-unstable.9) - 2026-12-30

### Added

- *(bytes)* [**breaking**] fix the block size at 32 KiB. Re-encode existing byte containers because the previous v1 header is incompatible ([#386](https://github.com/spiraldb/pivco/pull/386))
- *(metal)* add a checked scalar Metal decoder ([#382](https://github.com/spiraldb/pivco/pull/382))
- *(cuda)* support no_std with alloc in the Rust library ([#370](https://github.com/spiraldb/pivco/pull/370))
- *(oracle)* time alternative layouts within the selected file size ([#369](https://github.com/spiraldb/pivco/pull/369))
- *(cuda)* replay independent column decodes in one graph ([#368](https://github.com/spiraldb/pivco/pull/368))
- *(cuda)* decode Pivco byte streams with a reference kernel ([#354](https://github.com/spiraldb/pivco/pull/354))
- *(oracle)* select CPU and GPU streams under one size budget ([#363](https://github.com/spiraldb/pivco/pull/363))
- *(gpu)* fit decode costs and evaluate on held-out streams ([#352](https://github.com/spiraldb/pivco/pull/352))
- *(gpu)* prepare host decode plans from byte views ([#359](https://github.com/spiraldb/pivco/pull/359))
- *(oracle)* share byte candidate generation across CPU and GPU ([#358](https://github.com/spiraldb/pivco/pull/358))
- *(bytes)* add size-budgeted encoder modes that keep the ph or pha family ([#304](https://github.com/spiraldb/pivco/pull/304))
- *(cost)* report the SIMD target the decoder dispatches to ([#285](https://github.com/spiraldb/pivco/pull/285))

### Fixed

- *(oracle)* handle wrapped backend defaults in worker help ([#317](https://github.com/spiraldb/pivco/pull/317))

### Other

- *(bytes)* bound CPU decode scratch to one reusable allocation ([#385](https://github.com/spiraldb/pivco/pull/385))
- *(deps)* update marcoieni/release-plz-action digest to 657f8e1 ([#377](https://github.com/spiraldb/pivco/pull/377))
- *(deps)* update swatinem/rust-cache digest to d1527c8 ([#378](https://github.com/spiraldb/pivco/pull/378))
- *(metal)* report Metal decode latency to CodSpeed ([#384](https://github.com/spiraldb/pivco/pull/384))
- *(metal)* decode with SIMD-group kernels and a dispatch scheduler ([#383](https://github.com/spiraldb/pivco/pull/383))
- *(cuda)* report CUDA decode and copy latency to CodSpeed ([#381](https://github.com/spiraldb/pivco/pull/381))
- *(gpu)* share GPU parity fixtures across device backends ([#380](https://github.com/spiraldb/pivco/pull/380))
- *(gpu)* share descriptors and symbol tables, plan sliced batches ([#379](https://github.com/spiraldb/pivco/pull/379))
- *(decode)* share recursive traversal between CPU decode and GPU planning ([#357](https://github.com/spiraldb/pivco/pull/357))
- *(cuda)* fuse rANS roots with packed tail decoding ([#355](https://github.com/spiraldb/pivco/pull/355))
- *(cuda)* stage grouped tree merges in shared memory ([#367](https://github.com/spiraldb/pivco/pull/367))
- *(cuda)* specialize rare branches, deep chains and broad trees ([#366](https://github.com/spiraldb/pivco/pull/366))
- *(cuda)* fuse binary expansion with bitmap decoding ([#364](https://github.com/spiraldb/pivco/pull/364))
- *(cuda)* unpack packed tiles and merge shallow trees in registers ([#361](https://github.com/spiraldb/pivco/pull/361))
- *(cuda)* group bitmap preparation by length and rANS table ([#360](https://github.com/spiraldb/pivco/pull/360))
- *(cuda)* record paired measurements for the tree oracle ([#365](https://github.com/spiraldb/pivco/pull/365))
- *(cuda)* cover entropy tables, sparse bitmaps and corrupt streams ([#362](https://github.com/spiraldb/pivco/pull/362))
- *(cuda)* isolate CUDA builds and test graph execution on GPU runners ([#353](https://github.com/spiraldb/pivco/pull/353))
- *(oracle)* replay GPU measurements under size limits ([#351](https://github.com/spiraldb/pivco/pull/351))
- *(decode)* specialize leaf-pair parsing and short NEON expansion ([#314](https://github.com/spiraldb/pivco/pull/314))
- *(neon)* renormalize eight rANS lanes per table lookup ([#306](https://github.com/spiraldb/pivco/pull/306))
- *(bytes)* skip duplicate and over-budget streams before scoring ([#309](https://github.com/spiraldb/pivco/pull/309))
- *(encode)* separate dense rows from terminal updates in fast tree fitting ([#308](https://github.com/spiraldb/pivco/pull/308))
- run Miri on the AVX2 kernels at small sizes ([#349](https://github.com/spiraldb/pivco/pull/349))
- *(simd)* dispatch every SIMD op through per-arch files by CPU level ([#298](https://github.com/spiraldb/pivco/pull/298))
- *(bytes)* check block layouts and raw copy costs at boundaries ([#318](https://github.com/spiraldb/pivco/pull/318))
- *(oracle)* check that column estimates follow encoded block boundaries ([#324](https://github.com/spiraldb/pivco/pull/324))
- *(oracle)* compare blockwise and projected model picks on held-out streams ([#312](https://github.com/spiraldb/pivco/pull/312))
- *(oracle)* skip dominated rows when combining tree frontiers ([#323](https://github.com/spiraldb/pivco/pull/323))
- *(oracle)* skip dominated ranges in sorted tree frontiers ([#307](https://github.com/spiraldb/pivco/pull/307))
- state how tree choice and kernels are judged ([#288](https://github.com/spiraldb/pivco/pull/288))
- *(neon)* decode vertical tiles in output row order at every bit width ([#310](https://github.com/spiraldb/pivco/pull/310))
- *(oracle)* check cost-model rankings on held-out decode rounds ([#266](https://github.com/spiraldb/pivco/pull/266))
- *(oracle)* show real-column decode headroom with bench/oracle ([#264](https://github.com/spiraldb/pivco/pull/264))
- *(oracle)* refit per-op scales and score model picks per size tier ([#295](https://github.com/spiraldb/pivco/pull/295))
- *(oracle)* time the size-budget modes against their family's fastest stream ([#293](https://github.com/spiraldb/pivco/pull/293))
- *(oracle)* summarize preset measurements across columns per family ([#292](https://github.com/spiraldb/pivco/pull/292))
- *(oracle)* export the model's per-op breakdown for each stream ([#291](https://github.com/spiraldb/pivco/pull/291))
- *(oracle)* report A/A noise with --aa ([#290](https://github.com/spiraldb/pivco/pull/290))
- *(oracle)* time encoder presets per bitmap family ([#289](https://github.com/spiraldb/pivco/pull/289))
- *(oracle)* warm up and time each stream for a minimum sample ([#287](https://github.com/spiraldb/pivco/pull/287))
- *(oracle)* measure decode under explicit size limits ([#263](https://github.com/spiraldb/pivco/pull/263))
- *(oracle)* save and replay the measured Pareto frontier ([#261](https://github.com/spiraldb/pivco/pull/261))
- *(oracle)* refine measured trees with a random control ([#256](https://github.com/spiraldb/pivco/pull/256))
- *(oracle)* report repeated wins and inspect tree shapes ([#255](https://github.com/spiraldb/pivco/pull/255))
- *(oracle)* cache searches and pin replayable tree targets ([#254](https://github.com/spiraldb/pivco/pull/254))
- *(oracle)* measure checked decode with pivco-oracle --measure ([#253](https://github.com/spiraldb/pivco/pull/253))
- *(oracle)* add a standalone pivco-oracle tree search binary ([#252](https://github.com/spiraldb/pivco/pull/252))
- *(deps)* update dtolnay/rust-toolchain digest ([#300](https://github.com/spiraldb/pivco/pull/300))
- *(deps)* update marcoieni/release-plz-action digest to 9e6a522 ([#301](https://github.com/spiraldb/pivco/pull/301))
- remove redundant code and scope lint exceptions ([#305](https://github.com/spiraldb/pivco/pull/305))
- *(avx512)* cut byte-rANS encode to 2 gathers with zero-byte fast path ([#148](https://github.com/spiraldb/pivco/pull/148))
- add an encode matrix of kernel cells to CodSpeed ([#297](https://github.com/spiraldb/pivco/pull/297))
- *(avx512)* fuse the stacked root merges under a Flat3 child ([#303](https://github.com/spiraldb/pivco/pull/303))
- add a stacked two-merge cell under a Flat3 sibling to the kernel matrix ([#302](https://github.com/spiraldb/pivco/pull/302))
- harden the kernel matrix inputs, checks and reading rules ([#299](https://github.com/spiraldb/pivco/pull/299))
- *(x86)* count exceptions to a dominant byte with AVX2 ([#186](https://github.com/spiraldb/pivco/pull/186))
- add a kernel matrix of decode cells to CodSpeed ([#296](https://github.com/spiraldb/pivco/pull/296))
- add JPEG, PNG and Zstd entropy streams with a per-format vs-C table ([#212](https://github.com/spiraldb/pivco/pull/212))
- *(vs-c)* alternate head and base runs ([#283](https://github.com/spiraldb/pivco/pull/283))
- *(vs-c)* post a summary comment and link per-case tables ([#282](https://github.com/spiraldb/pivco/pull/282))
- *(all)* colour a row only when it clears A/A noise ([#281](https://github.com/spiraldb/pivco/pull/281))
- run the report script unit tests ([#280](https://github.com/spiraldb/pivco/pull/280))
- *(bytes)* choose vertical packing for 3–7 bit children by tile count ([#250](https://github.com/spiraldb/pivco/pull/250))
- *(neon)* compute bitmap prefix counts with intrinsics ([#223](https://github.com/spiraldb/pivco/pull/223))
- show how to reuse decode scratch across byte arrays ([#233](https://github.com/spiraldb/pivco/pull/233))

## [0.1.0-unstable.8](https://github.com/spiraldb/pivco/compare/pivco-v0.1.0-unstable.7...pivco-v0.1.0-unstable.8) - 2026-12-19

### Added

- *(format)* [**breaking**] add FormatVersion to target and check wire format versions ([#242](https://github.com/spiraldb/pivco/pull/242))
- *(bytes)* estimate block size and SIMD encode and decode costs ([#248](https://github.com/spiraldb/pivco/pull/248))
- *(viewer)* link the directory, node headers and block bodies ([#204](https://github.com/spiraldb/pivco/pull/204))

### Fixed

- *(bytes)* refit cached trees when layout inputs change ([#214](https://github.com/spiraldb/pivco/pull/214))

### Other

- *(format)* reorder the format guide from the tree down to the bytes ([#268](https://github.com/spiraldb/pivco/pull/268))
- *(format)* add a golden-file corpus for format version 1 ([#267](https://github.com/spiraldb/pivco/pull/267))
- *(miri)* run Miri tests in parallel shards and shrink the three slowest ([#257](https://github.com/spiraldb/pivco/pull/257))
- *(format)* add an illustrated format v1 guide for GitHub Pages ([#265](https://github.com/spiraldb/pivco/pull/265))
- *(viewer)* add a format overview page to the viewer site ([#258](https://github.com/spiraldb/pivco/pull/258))
- *(format)* add a one-page overview of how the format's parts nest ([#251](https://github.com/spiraldb/pivco/pull/251))
- *(bytes)* decode AVX2 vertical tiles directly into symbols ([#244](https://github.com/spiraldb/pivco/pull/244))
- *(bytes)* compare paired SIMD builds on Intel and Graviton ([#245](https://github.com/spiraldb/pivco/pull/245))
- *(bytes)* pack large three-bit subtrees vertically ([#210](https://github.com/spiraldb/pivco/pull/210))
- *(avx2)* decode vertical Flat3 tiles without staging codes ([#215](https://github.com/spiraldb/pivco/pull/215))
- *(avx512)* decode vertical rows with wrapping byte lookups ([#208](https://github.com/spiraldb/pivco/pull/208))
- *(neon)* decode vertical flat tiles directly to symbols ([#206](https://github.com/spiraldb/pivco/pull/206))
- *(bytes)* pack vertical tiles in one pass at depths 2 through 7 ([#211](https://github.com/spiraldb/pivco/pull/211))
- build both revisions in parallel and check for repeatable speedups ([#241](https://github.com/spiraldb/pivco/pull/241))
- shorten the bench/all PR comment to five columns ([#240](https://github.com/spiraldb/pivco/pull/240))
- compare fixed Flat3 layouts and automatic root decode ([#213](https://github.com/spiraldb/pivco/pull/213))
- *(decode)* write the last block directly into caller output ([#218](https://github.com/spiraldb/pivco/pull/218))
- *(x86)* finish sparse constant merges without padded scratch ([#237](https://github.com/spiraldb/pivco/pull/237))
- separate workspace allocation from byte decode throughput ([#236](https://github.com/spiraldb/pivco/pull/236))
- compare horizontal and vertical decode on the same Dickens tree ([#209](https://github.com/spiraldb/pivco/pull/209))
- *(avx512)* unpack four-bit codes during the root merge ([#198](https://github.com/spiraldb/pivco/pull/198))
- *(avx512)* load exact packed windows for flat subtrees ([#197](https://github.com/spiraldb/pivco/pull/197))
- *(avx512)* expand the last merge mask directly from padded inputs ([#196](https://github.com/spiraldb/pivco/pull/196))
- *(neon)* shuffle partial bytes at the end of symbol merges ([#195](https://github.com/spiraldb/pivco/pull/195))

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
