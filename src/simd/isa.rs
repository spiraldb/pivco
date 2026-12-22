// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Instruction-set tokens: the SIMD level a caller has proved the CPU supports.
//!
//! The block decoder picks a token once per block with [`with_isa!`] and passes it to every
//! kernel, so the kernels branch on the token instead of checking the CPU per call. A token's
//! answers are constants, so a decoder generic over it compiles to direct kernel calls.
//! [`Runtime`] answers by checking the CPU, for callers that do not hold a token.
//!
//! Only this module can make the x86 tokens, and only after checking the CPU (or when the build
//! enables their features, see [`super::x86::features`]): holding one is the proof the `unsafe`
//! kernel calls rely on. [`Isa`] is sealed, so no other module can implement it.

mod sealed {
    pub(crate) trait Sealed {}
}

/// A SIMD level the CPU is known to support. See the module docs.
pub(crate) trait Isa: sealed::Sealed + Copy {
    /// The CPU has every feature of [`super::x86::X86Features::avx512`], `AVX2` and `POPCNT`.
    #[cfg(target_arch = "x86_64")]
    fn avx512(self) -> bool;

    /// The CPU has `AVX2`.
    #[cfg(target_arch = "x86_64")]
    fn avx2(self) -> bool;

    /// The CPU has `POPCNT`.
    #[cfg(target_arch = "x86_64")]
    fn popcnt(self) -> bool;
}

/// Checks the CPU on every call: the level for callers that do not hold a token.
#[derive(Clone, Copy)]
pub(crate) struct Runtime;

impl sealed::Sealed for Runtime {}

impl Isa for Runtime {
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn avx512(self) -> bool {
        super::x86::features().avx512()
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn avx2(self) -> bool {
        super::x86::features().avx2()
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn popcnt(self) -> bool {
        super::x86::features().popcnt()
    }
}

/// No run-time SIMD: scalar kernels, plus NEON where the build enables it.
#[derive(Clone, Copy)]
pub(crate) struct Portable;

impl sealed::Sealed for Portable {}

impl Isa for Portable {
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn avx512(self) -> bool {
        false
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn avx2(self) -> bool {
        false
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn popcnt(self) -> bool {
        false
    }
}

/// Proof that the CPU has the `x86_512` kernels' features, `AVX2` and `POPCNT`.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct Avx512(());

#[cfg(target_arch = "x86_64")]
impl Avx512 {
    /// The token, if the CPU has the features.
    #[inline]
    pub(crate) fn detect() -> Option<Self> {
        let feats = super::x86::features();
        (feats.avx512() && feats.avx2() && feats.popcnt()).then_some(Self(()))
    }
}

#[cfg(target_arch = "x86_64")]
impl sealed::Sealed for Avx512 {}

#[cfg(target_arch = "x86_64")]
impl Isa for Avx512 {
    #[inline]
    fn avx512(self) -> bool {
        true
    }

    #[inline]
    fn avx2(self) -> bool {
        true
    }

    #[inline]
    fn popcnt(self) -> bool {
        true
    }
}

/// Proof that the CPU has `AVX2` and `POPCNT`.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct Avx2(());

#[cfg(target_arch = "x86_64")]
impl Avx2 {
    /// The token, if the CPU has the features.
    #[inline]
    pub(crate) fn detect() -> Option<Self> {
        let feats = super::x86::features();
        (feats.avx2() && feats.popcnt()).then_some(Self(()))
    }
}

#[cfg(target_arch = "x86_64")]
impl sealed::Sealed for Avx2 {}

#[cfg(target_arch = "x86_64")]
impl Isa for Avx2 {
    #[inline]
    fn avx512(self) -> bool {
        false
    }

    #[inline]
    fn avx2(self) -> bool {
        true
    }

    #[inline]
    fn popcnt(self) -> bool {
        true
    }
}

/// Evaluates `$body` with `$isa` bound to the best [`Isa`] token for this CPU.
///
/// `$body` is compiled once per token, so keep it to a call of a generic function. A token
/// whose features the build enables is picked with no CPU check, and the copies for the tokens
/// after it are never reached, so they drop out of the binary.
#[cfg(target_arch = "x86_64")]
macro_rules! with_isa {
    ($isa:ident => $body:expr) => {{
        if let Some($isa) = $crate::simd::isa::Avx512::detect() {
            $body
        } else if let Some($isa) = $crate::simd::isa::Avx2::detect() {
            $body
        } else {
            let $isa = $crate::simd::isa::Portable;
            $body
        }
    }};
}

/// Evaluates `$body` with `$isa` bound to the [`Isa`] token for this target.
#[cfg(not(target_arch = "x86_64"))]
macro_rules! with_isa {
    ($isa:ident => $body:expr) => {{
        let $isa = $crate::simd::isa::Portable;
        $body
    }};
}

pub(crate) use with_isa;
