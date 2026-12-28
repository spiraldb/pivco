// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Masked node bitmaps: a second bitmap says which bitmap bytes are stored.
//!
//! The body holds `ceil(B / 8)` mask bytes for a `B`-byte bitmap, then one literal byte per set
//! mask bit. The marker fixes the value of every other byte: `0x00`
//! ([`MaskedZeros`](BitmapMarker::MaskedZeros)), `0xFF` ([`MaskedOnes`](BitmapMarker::MaskedOnes))
//! or the byte before it ([`MaskedRepeat`](BitmapMarker::MaskedRepeat)). Unlike the static rANS
//! tables, which only see how rare the minority bit is, a mask also gains from rows that cluster.

use alloc::vec::Vec;
use core::mem::MaybeUninit;

use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_err;
use crate::simd::COMPRESS_SLACK;
use crate::simd::Level;
use crate::simd::Unmasked;
use crate::simd::compress_masked_bytes;
use crate::simd::expand_masked_bytes;
use crate::wire::BitmapMarker;

/// Bitmaps above this percentage of their raw size stay raw.
const MASK_MAX_RAW_PCT: usize = 94;
/// Bytes a masked bitmap must save over a raw one: a short node decodes in about the time that
/// expanding its bitmap takes.
const MASK_MIN_SAVING: usize = 8;

/// Bitmask of the bits a `len`-bit bitmap uses in its final byte.
#[inline]
const fn last_byte_bits(len: usize) -> u8 {
    0xFF >> ((8 - (len & 7)) & 7)
}

/// Whether a masked bitmap of `after_marker` header and body bytes is small enough to replace a
/// raw one of `nbytes`.
#[inline]
pub(crate) fn mask_passes_gate(after_marker: usize, nbytes: usize) -> bool {
    after_marker * 100 <= nbytes * MASK_MAX_RAW_PCT && after_marker + MASK_MIN_SAVING <= nbytes
}

/// Literal count and mask bytes, as `(header, body)` bytes.
#[inline]
pub(crate) const fn masked_sizes(nbytes: usize, count: usize) -> (usize, usize) {
    (2, nbytes.div_ceil(8) + count)
}

/// The cheapest masked encoding of one bitmap.
#[derive(Clone, Copy)]
pub(crate) struct MaskedPlan {
    marker: BitmapMarker,
    count: usize,
    /// Header and body bytes after the marker and `n_right`.
    pub after_marker: usize,
}

/// Counts the positions where `a` and `b` differ.
#[inline]
fn count_differences(a: &[u8], b: &[u8]) -> usize {
    // Byte-wide sums of short runs vectorize; a run of 128 cannot overflow one.
    a.chunks(128)
        .zip(b.chunks(128))
        .map(|(a, b)| usize::from(a.iter().zip(b).map(|(a, b)| u8::from(a != b)).sum::<u8>()))
        .sum()
}

/// Counts the bytes of `a` other than `fill`.
#[inline]
fn count_other(a: &[u8], fill: u8) -> usize {
    a.chunks(128)
        .map(|run| usize::from(run.iter().map(|&b| u8::from(b != fill)).sum::<u8>()))
        .sum()
}

/// Picks the masked marker with the fewest literals for the `len`-bit bitmap `bm`.
pub(crate) fn plan_masked(bm: &[u8], len: usize, mostly_ones: bool) -> MaskedPlan {
    let nbytes = bm.len();
    let (marker, fill) = if mostly_ones {
        (BitmapMarker::MaskedOnes, 0xFF)
    } else {
        (BitmapMarker::MaskedZeros, 0x00)
    };
    let last = nbytes - 1;
    let filled =
        count_other(&bm[..last], fill) + usize::from(bm[last] != fill & last_byte_bits(len));
    let repeated = usize::from(bm[0] != 0) + count_differences(&bm[1..], &bm[..last]);
    let (marker, count) = if repeated < filled {
        (BitmapMarker::MaskedRepeat, repeated)
    } else {
        (marker, filled)
    };
    let (header, body) = masked_sizes(nbytes, count);
    MaskedPlan {
        marker,
        count,
        after_marker: header + body,
    }
}

/// Appends the marker, `n_right` unless `both_leaves`, and count to `hdr_out`, and the mask and
/// literals to `body_out`.
pub(crate) fn write_masked(
    lvl: Level,
    plan: MaskedPlan,
    bm: &[u8],
    len: usize,
    n_right: Option<u16>,
    hdr_out: &mut Vec<u8>,
    body_out: &mut Vec<u8>,
) {
    hdr_out.push(plan.marker.to_byte());
    if let Some(n_right) = n_right {
        hdr_out.extend_from_slice(&n_right.to_le_bytes());
    }
    // At most 4096 bytes: a block has at most 32,768 values.
    hdr_out.extend_from_slice(&(plan.count as u16).to_le_bytes());

    let nbytes = bm.len();
    let mask_start = body_out.len();
    let lits_start = mask_start + nbytes.div_ceil(8);
    body_out.resize(lits_start + plan.count + COMPRESS_SLACK, 0);
    let (mask, lits) = body_out[mask_start..].split_at_mut(lits_start - mask_start);
    match plan.marker {
        BitmapMarker::MaskedRepeat => {
            let mut before = 0u64;
            mask_groups(mask, bm, |word| {
                let differs = word ^ (word << 8 | before);
                before = word >> 56;
                differs
            });
        }
        BitmapMarker::MaskedOnes => mask_groups(mask, bm, |word| !word),
        _ => mask_groups(mask, bm, |word| word),
    }
    let last = nbytes - 1;
    if let Some(m) = mask.last_mut() {
        // A partial group reads as padded with zeros, which select nothing.
        *m &= last_byte_bits(nbytes);
        if plan.marker == BitmapMarker::MaskedOnes && bm[last] == last_byte_bits(len) {
            *m &= !(1 << (last % 8));
        }
    }
    let written = compress_masked_bytes(lvl, mask, bm, lits);
    debug_assert_eq!(written, plan.count);
    body_out.truncate(lits_start + plan.count);
}

/// Sets each mask bit whose byte is non-zero in `differs` of its 8-byte group of `bm`.
#[inline]
fn mask_groups(mask: &mut [u8], bm: &[u8], mut differs: impl FnMut(u64) -> u64) {
    let (groups, tail) = bm.as_chunks::<8>();
    let mut last = [0u8; 8];
    last[..tail.len()].copy_from_slice(tail);
    for (m, group) in mask.iter_mut().zip(groups.iter().chain([&last])) {
        *m = nonzero_bytes(differs(u64::from_le_bytes(*group)));
    }
}

/// One bit per byte of `word`, set where the byte is not zero.
#[inline]
const fn nonzero_bytes(word: u64) -> u8 {
    const LOW7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    // The high bit of each byte becomes whether any of its bits is set.
    let high = (((word & LOW7) + LOW7) | word) & !LOW7;
    // Gathers bits 7, 15, ..., 63 into the top byte.
    ((high >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
}

/// Splits the mask and `count` literals of a `len`-bit bitmap off `body`, advancing `*bcur`.
#[inline]
pub(crate) fn parse_masked_body<'a>(
    body: &'a [u8],
    bcur: &mut usize,
    count: usize,
    len: usize,
) -> Result<&'a [u8]> {
    let nbytes = len.div_ceil(8);
    pivco_ensure!(
        count <= nbytes,
        "Invalid PIVCO masked bitmap count {count} for {nbytes} bytes"
    );
    let (_, size) = masked_sizes(nbytes, count);
    let end = bcur
        .checked_add(size)
        .filter(|&e| e <= body.len())
        .ok_or_else(|| pivco_err!("Truncated PIVCO masked bitmap ({size} bytes)"))?;
    let payload = &body[*bcur..end];
    *bcur = end;
    Ok(payload)
}

/// Expands a masked bitmap into `out[..len.div_ceil(8)]`, checking that the mask selects every
/// literal and sets no bit past the bitmap's end.
pub(crate) fn decode_masked<'s>(
    lvl: Level,
    payload: &[u8],
    len: usize,
    unmasked: Unmasked,
    out: &'s mut [MaybeUninit<u8>],
) -> Result<&'s [u8]> {
    let nbytes = len.div_ceil(8);
    pivco_ensure!(
        nbytes > 0 && out.len() >= nbytes,
        "PIVCO bitmap scratch too small ({} < {nbytes})",
        out.len()
    );
    let (mask, lits) = payload.split_at(nbytes.div_ceil(8));
    let out = expand_masked_bytes(lvl, mask, lits, unmasked, &mut out[..nbytes])
        .ok_or_else(|| pivco_err!("PIVCO bitmap mask disagrees with its {} bytes", lits.len()))?;
    out[nbytes - 1] &= last_byte_bits(len);
    Ok(out)
}
