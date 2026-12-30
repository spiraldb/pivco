// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#[path = "support/tree_cache.rs"]
mod tree_cache;

use pivco::{Compressor, Result, Strategy, decompress};
use tree_cache::TreeCache;

fn main() -> Result<()> {
    let mut cache = TreeCache::new(Strategy::Balanced);
    let mut compressor = Compressor::new();
    let mut wire = Vec::new();
    for (chunk, expected_hit) in [(b"abac", false), (b"abcd", false), (b"dcba", true)] {
        let chunk = chunk.repeat(1024);
        wire.clear();
        let hit = cache.compress_into(&mut compressor, &chunk, &mut wire)?;
        assert_eq!(hit, expected_hit);
        assert_eq!(decompress(&wire)?, chunk);
    }
    Ok(())
}
