// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Lower each user objective once. Block coding never sees a strategy or a search.
use crate::cost::Target;
use crate::search::Search;
use crate::{ByteOptions, FormatVersion, SizeBudget};

/// The encoder's objective. All strategies write self-contained streams.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Strategy {
    /// Favor encoding throughput with sampled histograms and raw bitmaps.
    Fast,
    /// Huffman coding with adaptive bitmap compression.
    #[default]
    Balanced,
    /// Keep the smallest actual container among the adaptive candidates.
    Compact,
    /// Preserve byte ordering for range predicates on compressed data.
    OrderPreserving,
    /// Favor fast decoding on this host within a tolerance of the smallest
    /// adaptive candidate. This can require several full encodes.
    Budgeted(SizeBudget),
}

#[derive(Clone, Copy)]
pub(crate) struct Plan {
    pub(crate) options: ByteOptions,
    pub(crate) search: Option<Search>,
}

impl Plan {
    pub(crate) fn single_tree(mut self) -> Self {
        self.options = self.options.with_segment_blocks(0);
        self
    }
}

impl Strategy {
    #[inline]
    pub(crate) fn plan(self, version: FormatVersion) -> Plan {
        let (base, search) = match self {
            Self::Fast => (ByteOptions::fast(), None),
            Self::Balanced => (ByteOptions::pha(), None),
            Self::OrderPreserving => (ByteOptions::op_pha(), None),
            Self::Compact => (ByteOptions::pha(), Some(Search::Smallest)),
            Self::Budgeted(budget) => (
                ByteOptions::pha(),
                Some(Search::Budgeted(budget, Target::detect())),
            ),
        };
        Plan {
            options: base.with_version(version),
            search,
        }
    }
}
