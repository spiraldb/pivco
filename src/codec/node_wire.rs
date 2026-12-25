// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Shared internal-node wire framing parser and deferred bitmap materializer used across block
//! decoding, point access, subtree skipping, and spine predicate evaluation.

use core::mem::MaybeUninit;

use crate::bitmap_mask::decode_masked;
use crate::bitmap_mask::parse_masked_body;
use crate::bitmap_rans::BM_RANS_STATE_BYTES;
use crate::bitmap_rans::decode_static_byte_rans_traced;
use crate::bitmap_rans::parse_rans_body;
use crate::bitmap_rans::parse_sparse_body;
use crate::bitmap_rans::scatter_sparse_indices;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_err;
use crate::inspect::Field;
use crate::inspect::Trace;
use crate::simd::Unmasked;
use crate::wire::BitmapMarker;

use super::read_hdr_u16;

/// Borrowed wire representation of a non-constant internal node's bitmap in `body`.
#[derive(Clone, Copy)]
pub(super) enum EncodedBitmap<'a> {
    /// Raw `ceil(n / 8)` LSB-first bitmap bytes.
    Raw(&'a [u8]),
    /// Sorted `u16` bit positions (`invert = false` for `SparseOnes`, `true` for `SparseZeros`).
    Sparse { idx_bytes: &'a [u8], invert: bool },
    /// A mask of the stored bitmap bytes, then those bytes.
    Masked {
        payload: &'a [u8],
        unmasked: Unmasked,
    },
    /// 32-lane static byte-rANS payload (states + renormalization words).
    Rans {
        payload: &'a [u8],
        flip: bool,
        table: u8,
    },
}

impl<'a> EncodedBitmap<'a> {
    /// Materializes this bitmap into a dense `ceil(len / 8)`-byte slice: zero-copy for [`Self::Raw`],
    /// otherwise scattering, expanding or rANS-decoding into `bm_scratch[..len.div_ceil(8)]`.
    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "hot Raw fast-path check; coded bitmaps materialize out of line"
    )]
    pub(super) fn materialize<'s>(
        self,
        lvl: crate::simd::Level,
        len: usize,
        bm_scratch: &'s mut [MaybeUninit<u8>],
        trace: &mut impl Trace,
    ) -> Result<&'s [u8]>
    where
        'a: 's,
    {
        if let Self::Raw(slice) = self {
            return Ok(slice);
        }
        self.materialize_coded(lvl, len, bm_scratch, trace)
    }

    #[inline(never)]
    fn materialize_coded<'s>(
        self,
        lvl: crate::simd::Level,
        len: usize,
        bm_scratch: &'s mut [MaybeUninit<u8>],
        trace: &mut impl Trace,
    ) -> Result<&'s [u8]>
    where
        'a: 's,
    {
        match self {
            Self::Raw(slice) => Ok(slice),
            Self::Sparse { idx_bytes, invert } => {
                let dense = scatter_sparse_indices(idx_bytes, len, invert, bm_scratch)?;
                Ok(dense)
            }
            Self::Masked { payload, unmasked } => {
                decode_masked(lvl, payload, len, unmasked, bm_scratch)
            }
            Self::Rans {
                payload,
                flip,
                table,
            } => {
                let nbytes = len.div_ceil(8);
                pivco_ensure!(
                    bm_scratch.len() >= nbytes,
                    "PIVCO bitmap scratch too small ({} < {nbytes})",
                    bm_scratch.len()
                );
                let dense = decode_static_byte_rans_traced(
                    lvl,
                    payload,
                    len,
                    flip,
                    usize::from(table),
                    &mut bm_scratch[..nbytes],
                    trace,
                )?;
                Ok(dense)
            }
        }
    }
}

/// Result of parsing one active internal node from `(node_headers, body)`.
#[derive(Clone, Copy)]
pub(super) enum ParsedNode<'a> {
    /// `0x01`: every value routes left (`n_right = 0`).
    AllZero,
    /// `0x02`: every value routes right (`n_right = n`).
    AllOne,
    /// Non-constant bitmap (`Raw`, `Sparse*`, `Masked*`, or `Rans`).
    Coded {
        /// Right-child count from `node_headers` (`0` when `both_leaves`).
        n_right: u16,
        /// Deferred bitmap payload in `body`.
        bm: EncodedBitmap<'a>,
    },
}

const _: () = assert!(size_of::<ParsedNode<'_>>() <= 32);

#[cold]
#[inline(never)]
fn err_truncated_hdr() -> crate::Error {
    pivco_err!("Truncated PIVCO block node_headers")
}

#[cold]
#[inline(never)]
fn err_n_right_exceeds(nr: u16, n: usize) -> crate::Error {
    pivco_err!("PIVCO node n_right ({nr}) exceeds node length ({n})")
}

#[cold]
#[inline(never)]
fn err_truncated_raw_bm(nbytes: usize) -> crate::Error {
    pivco_err!("Truncated PIVCO raw bitmap ({nbytes} bytes)")
}

/// Parses the rest of a masked node's header entry, and its body. Out of line, so that short nodes
/// with other bitmaps do not pay for it.
#[inline(never)]
fn parse_masked_node<'a>(
    marker: BitmapMarker,
    n: usize,
    hdr: &[u8],
    hcur: &mut usize,
    body: &'a [u8],
    bcur: &mut usize,
    trace: &mut impl Trace,
) -> Result<EncodedBitmap<'a>> {
    let count = read_hdr_u16(hdr, hcur)?;
    trace.header_field(*hcur - 2, *hcur, Field::MaskedCount(count));
    let start = *bcur;
    let payload = parse_masked_body(body, bcur, usize::from(count), n)?;
    let lits_start = *bcur - usize::from(count);
    trace.field(start, lits_start, Field::MaskedMask);
    if count > 0 {
        trace.field(lits_start, *bcur, Field::MaskedBytes);
    }
    let unmasked = match marker {
        BitmapMarker::MaskedZeros => Unmasked::Fill(0x00),
        BitmapMarker::MaskedOnes => Unmasked::Fill(0xFF),
        _ => Unmasked::Repeat,
    };
    Ok(EncodedBitmap::Masked { payload, unmasked })
}

/// Parses one internal node's `node_headers` entry and advances `hcur` and `bcur` past its
/// framing and `body` slice without materializing coded bitmaps.
///
/// Reports every wire field to `trace` (monomorphized; zero overhead for `&mut ()`).
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "hot per-node wire parser; inlining eliminates tracing overhead for &mut ()"
)]
pub(super) fn parse_internal_node_traced<'a>(
    both_leaves: bool,
    n: usize,
    hdr: &[u8],
    hcur: &mut usize,
    body: &'a [u8],
    bcur: &mut usize,
    trace: &mut impl Trace,
) -> Result<ParsedNode<'a>> {
    if *hcur >= hdr.len() {
        return Err(err_truncated_hdr());
    }
    // Most short nodes are raw, so test for it before the jump over every marker.
    let marker = match hdr[*hcur] {
        0x00 => BitmapMarker::Raw,
        byte => BitmapMarker::from_byte(byte)?,
    };
    trace.header_field(*hcur, *hcur + 1, Field::BitmapMarker(marker));
    *hcur += 1;

    match marker {
        BitmapMarker::AllZero => {
            trace.routed(0);
            return Ok(ParsedNode::AllZero);
        }
        BitmapMarker::AllOne => {
            trace.routed(n);
            return Ok(ParsedNode::AllOne);
        }
        BitmapMarker::Raw
        | BitmapMarker::SparseOnes
        | BitmapMarker::SparseZeros
        | BitmapMarker::MaskedZeros
        | BitmapMarker::MaskedOnes
        | BitmapMarker::MaskedRepeat
        | BitmapMarker::Rans { .. } => {}
    }

    let n_right = if both_leaves {
        0u16
    } else {
        let nr = read_hdr_u16(hdr, hcur)?;
        trace.header_field(*hcur - 2, *hcur, Field::NRight(nr));
        trace.routed(usize::from(nr));
        if usize::from(nr) > n {
            return Err(err_n_right_exceeds(nr, n));
        }
        nr
    };
    let n_right_usize = usize::from(n_right);

    let bm = match marker {
        BitmapMarker::Raw => {
            let nbytes = n.div_ceil(8);
            let start = *bcur;
            let Some(end) = start.checked_add(nbytes).filter(|&e| e <= body.len()) else {
                return Err(err_truncated_raw_bm(nbytes));
            };
            trace.field(start, end, Field::RawBitmap);
            *bcur = end;
            EncodedBitmap::Raw(&body[start..end])
        }
        sparse @ (BitmapMarker::SparseOnes | BitmapMarker::SparseZeros) => {
            let invert = sparse == BitmapMarker::SparseZeros;
            let count = if both_leaves {
                let c = read_hdr_u16(hdr, hcur)?;
                trace.header_field(*hcur - 2, *hcur, Field::SparseCount(c));
                usize::from(c)
            } else if invert {
                n - n_right_usize
            } else {
                n_right_usize
            };
            let pad_start = *bcur;
            let (idx_start, idx_bytes) = parse_sparse_body(body, bcur, count, n)?;
            if idx_start > pad_start {
                trace.field(pad_start, idx_start, Field::SparsePad);
            }
            trace.field(idx_start, *bcur, Field::SparsePositions);
            EncodedBitmap::Sparse { idx_bytes, invert }
        }
        masked @ (BitmapMarker::MaskedZeros
        | BitmapMarker::MaskedOnes
        | BitmapMarker::MaskedRepeat) => {
            parse_masked_node(masked, n, hdr, hcur, body, bcur, trace)?
        }
        BitmapMarker::Rans { flip, table } => {
            let coded_len_u16 = read_hdr_u16(hdr, hcur)?;
            trace.header_field(*hcur - 2, *hcur, Field::RansCodedLen(coded_len_u16));
            let pad_start = *bcur;
            let (states_start, payload) = parse_rans_body(body, bcur, usize::from(coded_len_u16))?;
            if states_start > pad_start {
                trace.field(pad_start, states_start, Field::RansPad);
            }
            let words_start = states_start + BM_RANS_STATE_BYTES;
            trace.field(states_start, words_start, Field::RansStates);
            trace.field(words_start, *bcur, Field::RansWords);
            EncodedBitmap::Rans {
                payload,
                flip,
                table,
            }
        }
        BitmapMarker::AllZero | BitmapMarker::AllOne => {
            unreachable!("constant markers handled above")
        }
    };

    Ok(ParsedNode::Coded { n_right, bm })
}
