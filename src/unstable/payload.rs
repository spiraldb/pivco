// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Tags in this module are specific to Unstable. Keep codec implementations
//! independent of the tags used to select and frame them.

use crate::Result;
use crate::error::{pivco_bail, pivco_ensure};
use alloc::vec::Vec;
use core::mem::MaybeUninit;

// Derive the parser, candidate order and both dispatch paths from the same
// declarations. Each registration owns a wire tag and a codec module.
macro_rules! codecs {
    ($(#[$doc:meta] $name:ident = $tag:literal => $module:ident,)+) => {
        /// A payload format that can compete with the normal PHA representation.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        #[non_exhaustive]
        #[repr(u8)]
        pub enum Codec {
            $(#[$doc] $name = $tag,)+
        }

        impl Codec {
            /// Candidates tried by [`crate::Compressor`], in tie-breaking order.
            pub const ALL: &'static [Self] = &[$(Self::$name,)+];

            pub(crate) fn parse(id: u8) -> Result<Self> {
                match id {
                    $($tag => Ok(Self::$name),)+
                    _ => pivco_bail!("Unknown experimental codec {id:#x}"),
                }
            }

            fn encode(self, src: &[u8], limit: usize, out: &mut Vec<u8>) -> bool {
                match self {
                    $(Self::$name => super::$module::encode(src, limit, out),)+
                }
            }

            fn decode_into(self, payload: &[u8], bits: usize, out: &mut [MaybeUninit<u8>]) -> Result<()> {
                match self {
                    $(Self::$name => super::$module::decode(payload, bits, out),)+
                }
            }
        }
    };
}

codecs! {
    /// Lagged XOR residuals under byte masks.
    Xor = 0x40 => xor,
    // Try small alphabets before models with context tables.
    // Put full byte codebooks last so earlier wins tighten their byte budget.
}

impl Codec {
    pub(crate) fn decode<'a>(
        self,
        payload: &[u8],
        bits: usize,
        out: &'a mut [MaybeUninit<u8>],
    ) -> Result<&'a [u8]> {
        let n = bits.div_ceil(8);
        pivco_ensure!(
            n <= out.len() && payload.len() < n,
            "Invalid experimental payload length"
        );
        let out = &mut out[..n];
        self.decode_into(payload, bits, out)?;
        // SAFETY: Each decoder initializes all n bytes before returning success.
        let bytes = unsafe { core::slice::from_raw_parts(out.as_ptr().cast::<u8>(), n) };
        if !bits.is_multiple_of(8) {
            pivco_ensure!(
                bytes[n - 1] >> (bits % 8) == 0,
                "Nonzero experimental payload padding"
            );
        }
        Ok(bytes)
    }
}

pub(crate) struct Selector<'a> {
    pub(crate) used: bool,
    pub(crate) codecs: &'a [Codec],
    pub(crate) scratch: Vec<u8>,
}

impl Selector<'_> {
    // Charge the complete replacement header and the minimum saving. Keep the
    // baseline on a tie. Losing trials never modify the caller's block.
    fn choose(&mut self, src: &[u8], budget: usize) -> Option<(Codec, &[u8])> {
        let mut limit = budget.min(src.len().saturating_sub(src.len() / 5 + 3));
        let mut best = None;
        self.scratch.clear();
        for &codec in self.codecs {
            if limit < 2 {
                break;
            }
            let start = self.scratch.len();
            if codec.encode(src, limit, &mut self.scratch) {
                limit = self.scratch.len() - start - 1;
                best = Some((codec, start));
            } else {
                self.scratch.truncate(start);
            }
        }
        best.map(|(id, start)| (id, &self.scratch[start..]))
    }

    // Only compressed flat nodes need headers. The preorder index makes
    // an optional record unambiguous when several flat nodes are adjacent.
    pub(crate) fn flat(
        &mut self,
        node: u16,
        headers: &mut Vec<u8>,
        body: &mut Vec<u8>,
        start: usize,
    ) {
        let n = (body.len() - start).saturating_sub(usize::from(!self.used));
        let Some((codec, bytes)) = self.choose(&body[start..], n.saturating_sub(6)) else {
            return;
        };
        headers.extend_from_slice(&[FLAT, node as u8, codec as u8]);
        headers.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
        body.truncate(start);
        body.extend_from_slice(bytes);
        self.used = true;
    }

    pub(crate) fn bitmap(
        &mut self,
        src: &[u8],
        headers: &mut Vec<u8>,
        body: &mut Vec<u8>,
        start: (usize, usize),
        right: Option<u16>,
    ) {
        let (h, b) = start;
        let old = headers.len() - h + body.len() - b;
        let overhead = if right.is_some() { 5 } else { 3 } + usize::from(!self.used);
        let Some((codec, bytes)) = self.choose(src, old.saturating_sub(overhead + 1)) else {
            return;
        };
        headers.truncate(h);
        body.truncate(b);
        headers.push(codec as u8);
        if let Some(count) = right {
            headers.extend_from_slice(&count.to_le_bytes());
        }
        headers.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
        body.extend_from_slice(bytes);
        self.used = true;
    }
}

pub(crate) const FLAT: u8 = 0x50;
// The optional record identifies a preorder node using a single byte.
const _: () = assert!(crate::tree::MAX_TREE_NODES <= u8::MAX as usize + 1);

/// Flat nodes are terminal, so one buffer serves all depths and blocks
/// independently of the scratch reserved for pending bitmap merges.
#[derive(Default)]
pub(crate) struct FlatScratch(Vec<MaybeUninit<u8>>);

impl FlatScratch {
    pub(crate) const fn new() -> Self {
        Self(Vec::new())
    }

    pub(crate) fn allocated_bytes(&self) -> usize {
        self.0.capacity()
    }

    pub(crate) fn read(
        &mut self,
        header: &[u8],
        body: &[u8],
        bits: usize,
    ) -> Result<(&[u8], usize, Codec)> {
        pivco_ensure!(header.len() >= 5, "Truncated experimental flat header");
        let codec = Codec::parse(header[2])?;
        let size = usize::from(u16::from_le_bytes([header[3], header[4]]));
        pivco_ensure!(body.len() >= size, "Truncated experimental flat payload");
        self.0.resize(bits.div_ceil(8), MaybeUninit::uninit());
        Ok((codec.decode(&body[..size], bits, &mut self.0)?, size, codec))
    }
}
