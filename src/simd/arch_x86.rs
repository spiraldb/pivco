// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! The kernel each `x86_64` level runs, for every op that takes a [`Level`].
//!
//! Each function here is called only from its op in `simd/mod.rs`, which checks the bounds the
//! kernels rely on. Each `unsafe` block calls kernels whose target features the level guarantees,
//! so a `Level` must come only from [`level`].

use super::x86;
use super::x86_512;
use super::x86_512_encode_spine;
use super::x86_encode_spine;

/// The best kernel set this CPU can run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Level {
    /// Portable code only.
    Scalar = 1,
    /// `AVX2` plus `POPCNT`.
    Avx2 = 2,
    /// The `AVX-512` set every `x86_512` kernel may use (`F`, `BW`, `DQ`, `VL`, `VBMI`, `VBMI2`,
    /// plus `BMI2` and `POPCNT`).
    Avx512 = 3,
    /// [`Level::Avx512`] plus the Ice Lake extensions `VPOPCNTDQ`, `GFNI` and `BITALG`.
    Avx512Ice = 4,
}

/// The level this build guarantees through its compile-time target features. Tests keep every
/// level reachable so they can switch backends off.
const FLOOR: Level = if cfg!(all(test, feature = "std")) {
    Level::Scalar
} else if cfg!(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl",
    target_feature = "avx512vbmi",
    target_feature = "avx512vbmi2",
    target_feature = "avx512dq",
    target_feature = "bmi2",
    target_feature = "popcnt",
    target_feature = "avx512vpopcntdq",
    target_feature = "gfni",
    target_feature = "avx512bitalg",
)) {
    Level::Avx512Ice
} else if cfg!(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl",
    target_feature = "avx512vbmi",
    target_feature = "avx512vbmi2",
    target_feature = "avx512dq",
    target_feature = "bmi2",
    target_feature = "popcnt",
)) {
    Level::Avx512
} else if cfg!(all(target_feature = "avx2", target_feature = "popcnt")) {
    Level::Avx2
} else {
    Level::Scalar
};

impl Level {
    /// The level to `match` on: never below [`FLOOR`]. The compiler drops the arms a build cannot
    /// take, and folds the whole `match` when the build guarantees the top level. In a baseline
    /// build this is a no-op.
    #[inline]
    pub(crate) fn get(self) -> Level {
        if (self as u8) < (FLOOR as u8) {
            FLOOR
        } else {
            self
        }
    }
}

/// Returns this CPU's level: a constant when the build guarantees the top level, otherwise one
/// relaxed atomic load after the first call. Tests that disable a backend see the lower level.
#[inline]
pub(crate) fn level() -> Level {
    #[cfg(all(test, feature = "std"))]
    {
        from_features(x86::features())
    }
    #[cfg(not(all(test, feature = "std")))]
    {
        use core::sync::atomic::AtomicU8;
        use core::sync::atomic::Ordering::Relaxed;

        static CACHE: AtomicU8 = AtomicU8::new(0);
        if matches!(FLOOR, Level::Avx512Ice) {
            return FLOOR;
        }
        let level = match CACHE.load(Relaxed) {
            1 => Level::Scalar,
            2 => Level::Avx2,
            3 => Level::Avx512,
            4 => Level::Avx512Ice,
            _ => {
                let level = from_features(x86::features());
                CACHE.store(level as u8, Relaxed);
                level
            }
        };
        level.get()
    }
}

fn from_features(f: x86::X86Features) -> Level {
    if f.avx512 && f.avx512_vpopcnt && f.avx512_hist {
        Level::Avx512Ice
    } else if f.avx512 {
        Level::Avx512
    } else if f.avx2 && f.popcnt {
        Level::Avx2
    } else {
        Level::Scalar
    }
}

pub(super) fn popcount_bits(lvl: Level, bm: &[u8], bit_len: usize) -> usize {
    // SAFETY: see the module docs.
    unsafe {
        match lvl.get() {
            Level::Scalar => super::popcount_bits_scalar(bm, bit_len),
            Level::Avx2 | Level::Avx512 if bit_len >= 512 => x86::popcount_bits_avx2(bm, bit_len),
            Level::Avx2 | Level::Avx512 => x86::popcount_bits_popcnt(bm, bit_len),
            Level::Avx512Ice => x86_512::popcount_bits_avx512(bm, bit_len),
        }
    }
}

pub(super) fn rank_before(lvl: Level, bm: &[u8], pos: usize) -> usize {
    popcount_bits(lvl, bm, pos)
}

pub(super) fn all_bytes_eq(lvl: Level, bytes: &[u8], expected: u8) -> bool {
    let len = bytes.len();
    // SAFETY: see the module docs.
    unsafe {
        match lvl.get() {
            Level::Avx512 | Level::Avx512Ice if len >= 64 => {
                x86_512::all_bytes_eq_avx512(bytes, expected)
            }
            Level::Avx2 | Level::Avx512 | Level::Avx512Ice if len >= 32 => {
                x86::all_bytes_eq_avx2(bytes, expected)
            }
            Level::Scalar | Level::Avx2 | Level::Avx512 | Level::Avx512Ice => {
                super::all_bytes_eq_scalar(bytes, expected)
            }
        }
    }
}

pub(super) fn pack_eq_bytes(lvl: Level, src: &[u8], target_sym: u8, bm: &mut [u8]) -> usize {
    // SAFETY: see the module docs.
    unsafe {
        match lvl.get() {
            Level::Avx2 if src.len() >= 32 => x86::pack_eq_bytes_avx2(src, target_sym, bm),
            Level::Scalar | Level::Avx2 => super::pack_eq_bytes_scalar(src, target_sym, bm),
            Level::Avx512 | Level::Avx512Ice => x86_512::pack_eq_bytes_avx512(src, target_sym, bm),
        }
    }
}

#[cfg(test)]
pub(super) fn encode_spine_available(lvl: Level) -> bool {
    match lvl.get() {
        Level::Scalar => false,
        Level::Avx2 | Level::Avx512 | Level::Avx512Ice => x86_encode_spine::fast_pext_available(),
    }
}

pub(super) fn encode_spine_bits(
    lvl: Level,
    src: &[u8],
    leaves: [u8; 2],
    root_right: bool,
    out: &mut [u8],
    stride: usize,
) -> Option<(usize, usize)> {
    // SAFETY: see the module docs. The guard adds `fast_pext_available`, which also verified
    // `BMI2`, and the borrows are disjoint.
    unsafe {
        match lvl.get() {
            Level::Scalar => None,
            Level::Avx2 | Level::Avx512 | Level::Avx512Ice
                if !x86_encode_spine::fast_pext_available() =>
            {
                None
            }
            Level::Avx2 if root_right => Some(x86_encode_spine::encode_spine_bits_fast::<true>(
                src, leaves, out, stride,
            )),
            Level::Avx2 => Some(x86_encode_spine::encode_spine_bits_fast::<false>(
                src, leaves, out, stride,
            )),
            Level::Avx512 => {
                let len = encode_spine_bits_512(src, leaves, root_right, out, stride);
                let ones = &out[stride..stride + len.div_ceil(8)];
                Some((len, x86::popcount_bits_avx2(ones, len)))
            }
            Level::Avx512Ice => {
                let len = encode_spine_bits_512(src, leaves, root_right, out, stride);
                let ones = &out[stride..stride + len.div_ceil(8)];
                Some((len, x86_512::popcount_bits_avx512(ones, len)))
            }
        }
    }
}

/// # Safety
/// The CPU must support the [`Level::Avx512`] set.
unsafe fn encode_spine_bits_512(
    src: &[u8],
    leaves: [u8; 2],
    root_right: bool,
    out: &mut [u8],
    stride: usize,
) -> usize {
    // SAFETY: the caller's contract.
    unsafe {
        if root_right {
            x86_512_encode_spine::encode_spine_bits_fast::<true>(src, leaves, out, stride)
        } else {
            x86_512_encode_spine::encode_spine_bits_fast::<false>(src, leaves, out, stride)
        }
    }
}

pub(super) fn merges_need_overread(lvl: Level, has_vec_vec: bool) -> bool {
    match lvl.get() {
        // AVX2 finishes constant-plus-vector merges a bitmap word at a time.
        Level::Scalar | Level::Avx2 => has_vec_vec,
        // AVX-512 masks its loads.
        Level::Avx512 | Level::Avx512Ice => false,
    }
}

pub(super) fn flat4_merge_available(lvl: Level) -> bool {
    match lvl.get() {
        Level::Scalar | Level::Avx2 => false,
        Level::Avx512 | Level::Avx512Ice => true,
    }
}

pub(super) fn merge_flat4(
    lvl: Level,
    bitmap: &[u8],
    packed: &[u8],
    symbols: &[u8; 256],
    right: &[u8],
    out: &mut [u8],
) -> usize {
    // SAFETY: see the module docs. The kernel runs only when the bitmap consumes exactly
    // `right.len()` bytes, so the remaining positions are packed codes.
    unsafe {
        let count = match lvl.get() {
            Level::Scalar | Level::Avx2 => unreachable!("checked by flat4_merge_available"),
            Level::Avx512 => x86::popcount_bits_avx2(bitmap, out.len()),
            Level::Avx512Ice => x86_512::popcount_bits_avx512(bitmap, out.len()),
        };
        if count == right.len() {
            x86_512::fused::merge_flat4_avx512(bitmap, packed, symbols, right, out);
        }
        count
    }
}
