// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Shared internal-node wire framing parser and deferred bitmap materializer used across block
//! decoding, point access, subtree skipping, prefix weight sums, and spine predicate evaluation.

use core::mem::MaybeUninit;

use crate::bitmap_rans::BM_RANS_STATE_BYTES;
use crate::bitmap_rans::decode_static_byte_rans_traced;
use crate::bitmap_rans::decode_static_byte_tans;
use crate::bitmap_rans::parse_rans_body;
use crate::bitmap_rans::parse_sparse_body;
use crate::bitmap_rans::parse_tans_body;
use crate::bitmap_rans::scatter_sparse_indices;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_err;
use crate::inspect::Field;
use crate::inspect::Trace;
use crate::wire::BitmapMarker;

use super::read_hdr_u16;

/// Borrowed wire representation of a non-constant internal node's bitmap in `body`.
#[derive(Clone, Copy)]
pub(super) enum EncodedBitmap<'a> {
    /// Raw `ceil(n / 8)` LSB-first bitmap bytes.
    Raw(&'a [u8]),
    /// Sorted `u16` bit positions (`invert = false` for `SparseOnes`, `true` for `SparseZeros`).
    Sparse { idx_bytes: &'a [u8], invert: bool },
    /// 32-lane static byte-rANS payload (states + renormalization words).
    Rans {
        payload: &'a [u8],
        flip: bool,
        table: u8,
    },
    /// 4-state `L=2048` static Bernoulli byte-tANS payload (backward bitstream + 4 states + sentinel).
    Tans {
        payload: &'a [u8],
        flip: bool,
        table: u8,
    },
}

impl<'a> EncodedBitmap<'a> {
    /// Materializes this bitmap into a dense `ceil(len / 8)`-byte slice: zero-copy for [`Self::Raw`],
    /// otherwise scattering or rANS-decoding into `bm_scratch[..len.div_ceil(8)]`.
    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "hot Raw fast-path check; Sparse/Rans materialize out of line"
    )]
    pub(super) fn materialize<'s>(
        self,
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
        self.materialize_coded(len, bm_scratch, trace)
    }

    #[inline(never)]
    fn materialize_coded<'s>(
        self,
        len: usize,
        bm_scratch: &'s mut [MaybeUninit<u8>],
        trace: &mut impl Trace,
    ) -> Result<&'s [u8]>
    where
        'a: 's,
    {
        let nbytes = len.div_ceil(8);
        match self {
            Self::Raw(slice) => Ok(slice),
            Self::Sparse { idx_bytes, invert } => {
                pivco_ensure!(
                    bm_scratch.len() >= nbytes,
                    "PIVCO bitmap scratch too small ({} < {nbytes})",
                    bm_scratch.len()
                );
                let dense =
                    scatter_sparse_indices(idx_bytes, len, invert, &mut bm_scratch[..nbytes])?;
                Ok(dense)
            }
            Self::Rans {
                payload,
                flip,
                table,
            } => {
                pivco_ensure!(
                    bm_scratch.len() >= nbytes,
                    "PIVCO bitmap scratch too small ({} < {nbytes})",
                    bm_scratch.len()
                );
                let dense = decode_static_byte_rans_traced(
                    payload,
                    len,
                    flip,
                    usize::from(table),
                    &mut bm_scratch[..nbytes],
                    trace,
                )?;
                Ok(dense)
            }
            Self::Tans {
                payload,
                flip,
                table,
            } => {
                pivco_ensure!(
                    bm_scratch.len() >= nbytes,
                    "PIVCO bitmap scratch too small ({} < {nbytes})",
                    bm_scratch.len()
                );
                let dense = decode_static_byte_tans(
                    payload,
                    len,
                    flip,
                    usize::from(table),
                    &mut bm_scratch[..nbytes],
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
    /// Non-constant bitmap (`Raw`, `SparseOnes`, `SparseZeros`, or `Rans`).
    Coded {
        /// Right-child count from `node_headers` (`0` when `both_leaves`).
        n_right: u16,
        /// Deferred bitmap payload in `body`.
        bm: EncodedBitmap<'a>,
    },
}

const _: () = assert!(core::mem::size_of::<ParsedNode<'_>>() <= 32);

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

/// Parses one internal node's `node_headers` entry and advances `hcur` and `bcur` past its
/// framing and `body` slice without materializing `Sparse*` or `Rans` bitmaps.
///
/// Reports every wire field to `trace` (monomorphized; zero overhead for `&mut ()`).
#[inline(always)]
#[expect(
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "hot per-node wire parser; inlining eliminates tracing overhead for &mut ()"
)]
pub(super) fn parse_internal_node_traced<'a>(
    both_leaves: bool,
    n: usize,
    hdr: &[u8],
    hcur: &mut usize,
    body: &'a [u8],
    bcur: &mut usize,
    b0: usize,
    trace: &mut impl Trace,
) -> Result<ParsedNode<'a>> {
    if *hcur >= hdr.len() {
        return Err(err_truncated_hdr());
    }
    let marker = BitmapMarker::from_byte(hdr[*hcur])?;
    trace.field(2 + *hcur, 3 + *hcur, Field::BitmapMarker(marker));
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
        | BitmapMarker::Rans { .. }
        | BitmapMarker::Tans { .. } => {}
    }

    let n_right = if both_leaves {
        0u16
    } else {
        let nr = read_hdr_u16(hdr, hcur)?;
        trace.field(*hcur, 2 + *hcur, Field::NRight(nr));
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
            trace.field(b0 + start, b0 + end, Field::RawBitmap);
            *bcur = end;
            EncodedBitmap::Raw(&body[start..end])
        }
        sparse @ (BitmapMarker::SparseOnes | BitmapMarker::SparseZeros) => {
            let invert = sparse == BitmapMarker::SparseZeros;
            let count = if both_leaves {
                let c = read_hdr_u16(hdr, hcur)?;
                trace.field(*hcur, 2 + *hcur, Field::SparseCount(c));
                usize::from(c)
            } else if invert {
                n - n_right_usize
            } else {
                n_right_usize
            };
            let pad_start = *bcur;
            let (idx_start, idx_bytes) = parse_sparse_body(body, bcur, count, n)?;
            if idx_start > pad_start {
                trace.field(b0 + pad_start, b0 + idx_start, Field::SparsePad);
            }
            trace.field(b0 + idx_start, b0 + *bcur, Field::SparsePositions);
            EncodedBitmap::Sparse { idx_bytes, invert }
        }
        BitmapMarker::Rans { flip, table } => {
            let coded_len_u16 = read_hdr_u16(hdr, hcur)?;
            trace.field(*hcur, 2 + *hcur, Field::RansCodedLen(coded_len_u16));
            let pad_start = *bcur;
            let (states_start, payload) = parse_rans_body(body, bcur, usize::from(coded_len_u16))?;
            if states_start > pad_start {
                trace.field(b0 + pad_start, b0 + states_start, Field::RansPad);
            }
            let words_start = b0 + states_start + BM_RANS_STATE_BYTES;
            trace.field(b0 + states_start, words_start, Field::RansStates);
            trace.field(words_start, b0 + *bcur, Field::RansWords);
            EncodedBitmap::Rans {
                payload,
                flip,
                table,
            }
        }
        BitmapMarker::Tans { flip, table } => {
            let coded_len_u16 = read_hdr_u16(hdr, hcur)?;
            trace.field(*hcur, 2 + *hcur, Field::TansCodedLen(coded_len_u16));
            let (start, payload) = parse_tans_body(body, bcur, usize::from(coded_len_u16))?;
            trace.field(b0 + start, b0 + *bcur, Field::TansPayload);
            (
                start,
                EncodedBitmap::Tans {
                    payload,
                    flip,
                    table,
                },
            )
        }
        BitmapMarker::AllZero | BitmapMarker::AllOne => {
            unreachable!("constant markers handled above")
        }
    };

    Ok(ParsedNode::Coded { n_right, bm })
}
