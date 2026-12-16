// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Flat code packing. Each full vertical tile is 64 independent LSB-first
//! streams interleaved one byte at a time. The tail is an ordinary flat stream.

use alloc::vec::Vec;

use crate::simd;

const LANES: usize = 64;

/// Smallest number of rows that ends each lane on a byte boundary.
pub(crate) const fn rows(depth: usize) -> usize {
    match depth {
        4 => 2,
        2 | 6 => 4,
        _ => 8,
    }
}

pub(crate) fn pack_flat_codes(
    vertical: bool,
    depth: u8,
    ranks: &[u8],
    base: u8,
    dst: &mut Vec<u8>,
) {
    let d = usize::from(depth);
    let tile = LANES * rows(d);
    if !vertical || ranks.len() < tile {
        return simd::pack_flat_codes(depth, ranks, base, dst);
    }
    if depth == 3 {
        let (tiles, tail) = ranks.as_chunks::<512>();
        let start = dst.len();
        dst.resize(start + tiles.len() * 192, 0);
        for (values, packed) in tiles.iter().zip(dst[start..].as_chunks_mut::<192>().0) {
            // Eight rows of three bits make three bytes per lane. Each output
            // byte is written once, including the two codes that straddle rows.
            for lane in 0..LANES {
                let code = |row: usize| values[row * LANES + lane].wrapping_sub(base);
                packed[lane] = code(0) | (code(1) << 3) | (code(2) << 6);
                packed[LANES + lane] =
                    (code(2) >> 2) | (code(3) << 1) | (code(4) << 4) | (code(5) << 7);
                packed[2 * LANES + lane] = (code(5) >> 1) | (code(6) << 2) | (code(7) << 5);
            }
        }
        if !tail.is_empty() {
            simd::pack_flat_codes(depth, tail, base, dst);
        }
        return;
    }
    let mut tiles = ranks.chunks_exact(tile);
    let size = tile * d / 8;
    let start = dst.len();
    dst.resize(start + tiles.len() * size, 0);
    for (values, packed) in tiles.by_ref().zip(dst[start..].chunks_exact_mut(size)) {
        for (row, codes) in values.as_chunks::<LANES>().0.iter().enumerate() {
            let bit = row * d;
            let offset = bit / 8 * LANES;
            let shift = bit % 8;
            for lane in 0..LANES {
                let code = codes[lane].wrapping_sub(base);
                packed[offset + lane] |= code << shift;
                if shift + d > 8 {
                    packed[offset + LANES + lane] = code >> (8 - shift);
                }
            }
        }
    }
    if !tiles.remainder().is_empty() {
        simd::pack_flat_codes(depth, tiles.remainder(), base, dst);
    }
}

/// Returns None for the horizontal tail.
pub(crate) fn code_at(packed: &[u8], n: usize, d: usize, pos: usize) -> Option<u8> {
    let tile = LANES * rows(d);
    let start = pos / tile * tile;
    if start + tile > n {
        return None;
    }
    let bit = (pos % tile / LANES) * d;
    let byte = start * d / 8 + bit / 8 * LANES + pos % LANES;
    Some(read_code(packed, byte, bit % 8, d))
}

#[inline]
fn read_code(bytes: &[u8], byte: usize, shift: usize, d: usize) -> u8 {
    let mut code = bytes[byte] >> shift;
    if shift + d > 8 {
        code |= bytes[byte + LANES] << (8 - shift);
    }
    code & ((1 << d) - 1)
}

pub(crate) fn unpack_flat_codes(
    vertical: bool,
    depth: u8,
    n: usize,
    packed: &[u8],
    lut: &[u8; 256],
    out: &mut [u8],
) {
    let d = usize::from(depth);
    let tile = LANES * rows(d);
    if !vertical || n < tile {
        return simd::unpack_flat_codes(depth, n, packed, lut, out);
    }
    let (full, tail) = out[..n].split_at_mut(n / tile * tile);
    let (src, rest) = packed.split_at(full.len() * d / 8);
    unpack_tiles(depth, src, lut, full);
    if !tail.is_empty() {
        simd::unpack_flat_codes(depth, tail.len(), rest, lut, tail);
    }
}

fn unpack_tiles(depth: u8, src: &[u8], lut: &[u8; 256], full: &mut [u8]) {
    #[cfg(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    if simd::try_unpack_vertical(depth, src, lut, full) {
        return;
    }
    let d = usize::from(depth);
    let tile = LANES * rows(d);
    let size = tile * d / 8;
    let mask = (1 << d) - 1;
    let mut codes = [0u8; LANES * 8];
    for (bytes, dst) in src.chunks_exact(size).zip(full.chunks_exact_mut(tile)) {
        let codes = &mut codes[..tile];
        for (row, values) in codes.as_chunks_mut::<LANES>().0.iter_mut().enumerate() {
            let bit = row * d;
            let offset = bit / 8 * LANES;
            let shift = bit % 8;
            for lane in 0..LANES {
                values[lane] = read_code(bytes, offset + lane, shift, d);
            }
        }
        simd::map_bytes_lut_bounded(codes, lut, mask, dst);
    }
}
