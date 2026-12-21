// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Flat code packing. Each full vertical tile is 64 independent LSB-first
//! streams interleaved one byte at a time. The tail is an ordinary flat stream.

use alloc::vec::Vec;

use crate::simd;

pub(crate) const LANES: usize = 64;

/// Smallest number of rows that ends each lane on a byte boundary.
pub(crate) const fn rows(depth: usize) -> usize {
    match depth {
        4 => 2,
        2 | 6 => 4,
        _ => 8,
    }
}

/// Number of codes in a complete vertical tile.
pub(crate) const fn tile_len(depth: usize) -> usize {
    LANES * rows(depth)
}

pub(crate) fn pack_flat_codes(
    lvl: simd::Level,
    vertical: bool,
    depth: u8,
    ranks: &[u8],
    base: u8,
    dst: &mut Vec<u8>,
) {
    if !vertical || ranks.len() < tile_len(usize::from(depth)) {
        return simd::pack_flat_codes(lvl, depth, ranks, base, dst);
    }
    match depth {
        2 => pack_tiles::<2>(lvl, ranks, base, dst),
        3 => pack_tiles::<3>(lvl, ranks, base, dst),
        4 => pack_tiles::<4>(lvl, ranks, base, dst),
        5 => pack_tiles::<5>(lvl, ranks, base, dst),
        6 => pack_tiles::<6>(lvl, ranks, base, dst),
        7 => pack_tiles::<7>(lvl, ranks, base, dst),
        _ => unreachable!(),
    }
}

// Specialize the row shifts at compile time so the compiler can vectorize across lanes.
fn pack_tiles<const D: usize>(lvl: simd::Level, ranks: &[u8], base: u8, dst: &mut Vec<u8>) {
    let tile = tile_len(D);
    let size = tile * D / 8;
    let mut tiles = ranks.chunks_exact(tile);
    let start = dst.len();
    dst.resize(start + tiles.len() * size, 0);
    for (values, packed) in tiles.by_ref().zip(dst[start..].chunks_exact_mut(size)) {
        for lane in 0..LANES {
            let mut byte = 0;
            for row in 0..rows(D) {
                let bit = row * D;
                let shift = bit % 8;
                let code = values[row * LANES + lane].wrapping_sub(base);
                byte |= code << shift;
                if shift + D >= 8 {
                    packed[bit / 8 * LANES + lane] = byte;
                    // Carry only the high bits of a code that straddles two bytes.
                    byte = if shift + D > 8 {
                        code >> (8 - shift)
                    } else {
                        0
                    };
                }
            }
        }
    }
    if !tiles.remainder().is_empty() {
        simd::pack_flat_codes(lvl, D as u8, tiles.remainder(), base, dst);
    }
}

/// Returns None for the horizontal tail.
pub(crate) fn code_at(packed: &[u8], n: usize, d: usize, pos: usize) -> Option<u8> {
    let tile = tile_len(d);
    let start = pos / tile * tile;
    if start + tile > n {
        return None;
    }
    let bit = (pos % tile / LANES) * d;
    let byte = start * d / 8 + bit / 8 * LANES + pos % LANES;
    Some(read_code(packed, byte, bit % 8, d))
}

#[inline]
pub(crate) fn read_code(bytes: &[u8], byte: usize, shift: usize, d: usize) -> u8 {
    let mut code = bytes[byte] >> shift;
    if shift + d > 8 {
        code |= bytes[byte + LANES] << (8 - shift);
    }
    code & ((1 << d) - 1)
}

#[inline]
pub(crate) fn unpack_flat_codes(
    lvl: simd::Level,
    vertical: bool,
    depth: u8,
    n: usize,
    packed: &[u8],
    lut: &[u8; 256],
    out: &mut [u8],
) {
    if vertical {
        unpack_vertical(lvl, depth, n, packed, lut, out);
    } else {
        simd::unpack_flat_codes(lvl, depth, n, packed, lut, out);
    }
}

// Keep the width-specialized kernels and scalar scratch off the horizontal path.
#[inline(never)]
fn unpack_vertical(
    lvl: simd::Level,
    depth: u8,
    n: usize,
    packed: &[u8],
    lut: &[u8; 256],
    out: &mut [u8],
) {
    let d = usize::from(depth);
    let tile = tile_len(d);
    if n < tile {
        return simd::unpack_flat_codes(lvl, depth, n, packed, lut, out);
    }
    let (full, tail) = out[..n].split_at_mut(n / tile * tile);
    let (src, rest) = packed.split_at(full.len() * d / 8);
    simd::unpack_vertical_tiles(lvl, depth, src, lut, full);
    if !tail.is_empty() {
        simd::unpack_flat_codes(lvl, depth, tail.len(), rest, lut, tail);
    }
}
