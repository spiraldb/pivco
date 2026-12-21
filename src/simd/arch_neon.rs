// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! The kernel each `aarch64` NEON level runs, for every op that takes a [`Level`].
//!
//! NEON is enabled at compile time. Each function here is called only from its op in
//! `simd/mod.rs`, which checks the bounds the kernels rely on.

use super::neon;

/// The kernel set a call may use. Only [`level`] makes one, so holding one proves the CPU
/// supports it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Level(Kind);

/// The kernel set this build runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// Portable code only. Tests that disable NEON run at this level.
    Scalar,
    /// `aarch64` NEON, known at compile time.
    Neon,
}

impl Level {
    /// The level to `match` on. Outside tests this is always [`Kind::Neon`], so every `match`
    /// folds to its NEON arm.
    #[inline]
    fn get(self) -> Kind {
        if cfg!(all(test, feature = "std")) {
            self.0
        } else {
            Kind::Neon
        }
    }
}

/// Returns [`Kind::Neon`], unless a test disabled it.
#[inline]
pub(crate) fn level() -> Level {
    if super::neon_disabled_for_tests() {
        Level(Kind::Scalar)
    } else {
        Level(Kind::Neon)
    }
}

pub(super) fn popcount_bits(lvl: Level, bm: &[u8], bit_len: usize) -> usize {
    match lvl.get() {
        // The kernel's `u16` lane counters cover at most 524,280 bits.
        // SAFETY: NEON is enabled at compile time.
        Kind::Neon if (128..=524_280).contains(&bit_len) => unsafe {
            neon::popcount_bits_neon(bm, bit_len)
        },
        Kind::Scalar | Kind::Neon => super::popcount_bits_scalar(bm, bit_len),
    }
}

pub(super) fn rank_before(lvl: Level, bm: &[u8], pos: usize) -> usize {
    match lvl.get() {
        // Mask the vector holding `pos` rather than count up to 15 trailing bytes one by one.
        // SAFETY: NEON is enabled at compile time, and the guard covers the kernel's bounds.
        Kind::Neon if pos < 524_288 && pos / 128 < bm.len() / 16 => unsafe {
            neon::rank_before_neon(bm, pos)
        },
        // SAFETY: NEON is enabled at compile time.
        Kind::Neon if (128..=524_280).contains(&pos) => unsafe {
            neon::popcount_bits_neon(bm, pos)
        },
        Kind::Scalar | Kind::Neon => super::popcount_bits_scalar(bm, pos),
    }
}

pub(super) fn all_bytes_eq(lvl: Level, bytes: &[u8], expected: u8) -> bool {
    match lvl.get() {
        // SAFETY: NEON is enabled at compile time.
        Kind::Neon if bytes.len() >= 16 => unsafe { neon::all_bytes_eq_neon(bytes, expected) },
        Kind::Scalar | Kind::Neon => super::all_bytes_eq_scalar(bytes, expected),
    }
}

pub(super) fn pack_eq_bytes(lvl: Level, src: &[u8], target_sym: u8, bm: &mut [u8]) -> usize {
    match lvl.get() {
        // SAFETY: NEON is enabled at compile time.
        Kind::Neon if src.len() >= 8 => unsafe { neon::pack_eq_bytes_neon(src, target_sym, bm) },
        Kind::Scalar | Kind::Neon => super::pack_eq_bytes_scalar(src, target_sym, bm),
    }
}

#[cfg(test)]
pub(super) fn encode_spine_available(lvl: Level) -> bool {
    match lvl.get() {
        Kind::Scalar | Kind::Neon => false,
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
        Kind::Scalar | Kind::Neon => None,
    }
}

pub(super) fn merges_need_overread(lvl: Level, _has_vec_vec: bool) -> bool {
    match lvl.get() {
        Kind::Scalar | Kind::Neon => true,
    }
}

pub(super) fn flat4_merge_available(lvl: Level) -> bool {
    match lvl.get() {
        Kind::Scalar | Kind::Neon => false,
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
        Kind::Scalar | Kind::Neon => unreachable!("checked by flat4_merge_available"),
    }
}

/// # Safety
/// The bounds and aliasing contract of `simd::merge_vec_vec_raw`.
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn merge_vec_vec(
    lvl: Level,
    bm: &[u8],
    k: usize,
    l_base: *const u8,
    l_len: usize,
    r_base: *const u8,
    r_len: usize,
    out_ptr: *mut u8,
) -> usize {
    // SAFETY: NEON is enabled at compile time, plus the caller's contract.
    unsafe {
        match lvl.get() {
            Kind::Neon if l_len >= 16 && r_len >= 16 => {
                neon::merge_vec_vec_neon(bm, k, l_base, l_len, r_base, r_len, out_ptr)
            }
            Kind::Scalar | Kind::Neon => {
                super::merge_vec_vec_tail_raw(bm, 0, k, l_base, 0, l_len, r_base, 0, r_len, out_ptr)
            }
        }
    }
}

/// # Safety
/// The bounds and aliasing contract of `simd::merge_cst_side_raw`.
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn merge_cst_side<const INVERT: bool>(
    lvl: Level,
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    v_len: usize,
    vector_count: usize,
    out_ptr: *mut u8,
) -> usize {
    // SAFETY: NEON is enabled at compile time, plus the caller's contract.
    unsafe {
        match lvl.get() {
            Kind::Neon if v_len >= 16 => neon::merge_cst_side_neon::<INVERT>(
                bm,
                k,
                cst_sym,
                v_base,
                v_len,
                vector_count.saturating_mul(8) < k,
                out_ptr,
            ),
            Kind::Scalar | Kind::Neon => super::merge_cst_side_tail_raw::<INVERT>(
                bm, 0, k, cst_sym, v_base, 0, v_len, out_ptr,
            ),
        }
    }
}

pub(super) fn merge_cst_cst(lvl: Level, bm: &[u8], k: usize, cst0: u8, cst1: u8, out: &mut [u8]) {
    match lvl.get() {
        // SAFETY: NEON is enabled at compile time. `out.len() == k`.
        Kind::Neon => unsafe { neon::merge_cst_cst_neon(bm, k, cst0, cst1, out) },
        Kind::Scalar => super::merge_cst_cst_scalar(bm, k, cst0, cst1, out),
    }
}
