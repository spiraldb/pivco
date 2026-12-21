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

/// Returns this CPU's level. A build that enables the whole [`Level::Avx512Ice`] set gets a
/// constant, so every `match` on it folds away. Otherwise this is one relaxed atomic load after
/// the first call. Tests that disable a backend see the lower level.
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
        if cfg!(all(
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
            return Level::Avx512Ice;
        }
        match CACHE.load(Relaxed) {
            1 => Level::Scalar,
            2 => Level::Avx2,
            3 => Level::Avx512,
            4 => Level::Avx512Ice,
            _ => {
                let level = from_features(x86::features());
                CACHE.store(level as u8, Relaxed);
                level
            }
        }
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
        match lvl {
            Level::Scalar => super::popcount_bits_scalar(bm, bit_len),
            Level::Avx2 | Level::Avx512 if bit_len >= 512 => x86::popcount_bits_avx2(bm, bit_len),
            Level::Avx2 | Level::Avx512 => x86::popcount_bits_popcnt(bm, bit_len),
            Level::Avx512Ice => x86_512::popcount_bits_avx512(bm, bit_len),
        }
    }
}

pub(super) fn all_bytes_eq(lvl: Level, bytes: &[u8], expected: u8) -> bool {
    let len = bytes.len();
    // SAFETY: see the module docs.
    unsafe {
        match lvl {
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
        match lvl {
            Level::Avx2 if src.len() >= 32 => x86::pack_eq_bytes_avx2(src, target_sym, bm),
            Level::Scalar | Level::Avx2 => super::pack_eq_bytes_scalar(src, target_sym, bm),
            Level::Avx512 | Level::Avx512Ice => x86_512::pack_eq_bytes_avx512(src, target_sym, bm),
        }
    }
}

pub(super) fn encode_spine_available(lvl: Level) -> bool {
    match lvl {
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
) -> (usize, usize) {
    // SAFETY: see the module docs. `fast_pext_available` also verified `BMI2` for the `AVX2`
    // kernel, and the borrows are disjoint.
    unsafe {
        match lvl {
            Level::Scalar => unreachable!("checked by encode_spine_available"),
            Level::Avx2 if root_right => {
                x86_encode_spine::encode_spine_bits_fast::<true>(src, leaves, out, stride)
            }
            Level::Avx2 => {
                x86_encode_spine::encode_spine_bits_fast::<false>(src, leaves, out, stride)
            }
            Level::Avx512 | Level::Avx512Ice => {
                let child_len = if root_right {
                    x86_512_encode_spine::encode_spine_bits_fast::<true>(src, leaves, out, stride)
                } else {
                    x86_512_encode_spine::encode_spine_bits_fast::<false>(src, leaves, out, stride)
                };
                let ones = &out[stride..stride + child_len.div_ceil(8)];
                (child_len, popcount_bits(lvl, ones, child_len))
            }
        }
    }
}
