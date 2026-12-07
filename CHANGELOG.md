# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
- Speed up wide Pow2-Bin integer decoding on AVX2 ([#99](https://github.com/spiraldb/pivco/pull/99))
- Write root-only spine predicate bitmaps directly into PackedBits ([#89](https://github.com/spiraldb/pivco/pull/89))
- Skip unused tree tables and scratch buffer on decode ([#84](https://github.com/spiraldb/pivco/pull/84))
- Speed up AVX2 rank partitioning with 32-byte compare and p16rev ([#105](https://github.com/spiraldb/pivco/pull/105))
- Speed up byte-rANS bitmap decoding on AVX2 ([#91](https://github.com/spiraldb/pivco/pull/91))
- *(neon)* restore software pipeline in merge_vec_vec_neon and merge_cst_side_neon ([#106](https://github.com/spiraldb/pivco/pull/106))
- Speed up AVX2 D=7 flat code packing ([#94](https://github.com/spiraldb/pivco/pull/94))
- Speed up NEON 2-leaf merges without GPR-to-SIMD moves ([#90](https://github.com/spiraldb/pivco/pull/90))
