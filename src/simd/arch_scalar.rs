// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Targets without SIMD kernels run the portable version of every op.

/// The kernel set a call may use. Only [`level`] makes one, so holding one proves the CPU
/// supports it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Level(Kind);

/// The only level on this target.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// Portable code only.
    Scalar,
}

impl Level {
    /// The level to `match` on.
    #[inline]
    fn get(self) -> Kind {
        self.0
    }
}

/// Returns [`Kind::Scalar`].
#[inline]
pub(crate) fn level() -> Level {
    Level(Kind::Scalar)
}

pub(super) fn popcount_bits(lvl: Level, bm: &[u8], bit_len: usize) -> usize {
    match lvl.get() {
        Kind::Scalar => super::popcount_bits_scalar(bm, bit_len),
    }
}

pub(super) fn rank_before(lvl: Level, bm: &[u8], pos: usize) -> usize {
    match lvl.get() {
        Kind::Scalar => super::popcount_bits_scalar(bm, pos),
    }
}

pub(super) fn all_bytes_eq(lvl: Level, bytes: &[u8], expected: u8) -> bool {
    match lvl.get() {
        Kind::Scalar => super::all_bytes_eq_scalar(bytes, expected),
    }
}

pub(super) fn pack_eq_bytes(lvl: Level, src: &[u8], target_sym: u8, bm: &mut [u8]) -> usize {
    match lvl.get() {
        Kind::Scalar => super::pack_eq_bytes_scalar(src, target_sym, bm),
    }
}

#[cfg(test)]
pub(super) fn encode_spine_available(lvl: Level) -> bool {
    match lvl.get() {
        Kind::Scalar => false,
    }
}

pub(super) fn encode_spine_bits(
    lvl: Level,
    _src: &[u8],
    _leaves: [u8; 2],
    _root_right: bool,
    _out: &mut [u8],
    _stride: usize,
) -> Option<(usize, usize)> {
    match lvl.get() {
        Kind::Scalar => None,
    }
}

pub(super) fn merges_need_overread(lvl: Level, _has_vec_vec: bool) -> bool {
    match lvl.get() {
        Kind::Scalar => true,
    }
}

pub(super) fn flat4_merge_available(lvl: Level) -> bool {
    match lvl.get() {
        Kind::Scalar => false,
    }
}

pub(super) fn merge_flat4(
    lvl: Level,
    _bitmap: &[u8],
    _packed: &[u8],
    _symbols: &[u8; 256],
    _right: &[u8],
    _out: &mut [u8],
) -> usize {
    match lvl.get() {
        Kind::Scalar => unreachable!("checked by flat4_merge_available"),
    }
}
