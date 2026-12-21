// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! The SIMD level a call runs at.
//!
//! Each public entry point reads [`level`] once and passes it down to every op it reaches. Each op
//! `match`es on it with no wildcard arm, so the match names what every level runs. A variant exists
//! only on the targets that can run it, and its arms carry the same `cfg`, so a missing arm is a
//! compile error on that target.
//!
//! The `unsafe` arms trust the value: obtain a `Level` only from [`level`], never by naming a
//! variant other than [`Level::Scalar`].
//!
//! Follow-up: kernels can't inline into the baseline-compiled codec. A zero-sized token type per
//! level (`match S::LEVEL`), with one `#[target_feature]` entry per level at each public function
//! and recursion point, would let them inline. A microbenchmark gained about 20% at 64-byte nodes and
//! nothing at 2 KiB, so measure node sizes first.

/// The best kernel set this CPU can run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Level {
    /// Portable code only.
    Scalar = 1,
    /// `aarch64` NEON, known at compile time.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    Neon = 2,
    /// `AVX2` plus `POPCNT`.
    #[cfg(target_arch = "x86_64")]
    Avx2 = 3,
    /// The `AVX-512` set every `x86_512` kernel may use (`F`, `BW`, `DQ`, `VL`, `VBMI`, `VBMI2`,
    /// plus `BMI2` and `POPCNT`).
    #[cfg(target_arch = "x86_64")]
    Avx512 = 4,
    /// [`Level::Avx512`] plus the Ice Lake extensions `VPOPCNTDQ`, `GFNI` and `BITALG`.
    #[cfg(target_arch = "x86_64")]
    Avx512Ice = 5,
}

/// Returns the level for this call: a constant on NEON targets, and one relaxed atomic load on
/// `x86_64` after the first call. Tests that disable a backend see the lower level.
#[inline]
pub(crate) fn level() -> Level {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if super::neon_disabled_for_tests() {
            Level::Scalar
        } else {
            Level::Neon
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86_level()
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        Level::Scalar
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn x86_level() -> Level {
    // Tests toggle backends per thread, so they skip the process-wide cache.
    #[cfg(all(test, feature = "std"))]
    {
        from_features(super::x86::features())
    }
    #[cfg(not(all(test, feature = "std")))]
    {
        use core::sync::atomic::AtomicU8;
        use core::sync::atomic::Ordering::Relaxed;

        static CACHE: AtomicU8 = AtomicU8::new(0);
        match CACHE.load(Relaxed) {
            1 => Level::Scalar,
            3 => Level::Avx2,
            4 => Level::Avx512,
            5 => Level::Avx512Ice,
            _ => {
                let level = from_features(super::x86::features());
                CACHE.store(level as u8, Relaxed);
                level
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn from_features(f: super::x86::X86Features) -> Level {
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
