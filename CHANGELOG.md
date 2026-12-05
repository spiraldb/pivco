# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0-unstable.2](https://github.com/spiraldb/pivco/compare/pivco-v0.1.0-unstable.1...pivco-v0.1.0-unstable.2) - 2026-12-05

### Other

- *(neon)* restore software pipeline in merge_vec_vec_neon and merge_cst_side_neon ([#106](https://github.com/spiraldb/pivco/pull/106))
- Speed up AVX2 D=7 flat code packing ([#94](https://github.com/spiraldb/pivco/pull/94))
- Speed up NEON 2-leaf merges without GPR-to-SIMD moves ([#90](https://github.com/spiraldb/pivco/pull/90))
