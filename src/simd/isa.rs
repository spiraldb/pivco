// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Instruction-set tokens: the SIMD level a caller has proved the CPU supports.
//!
//! The block decoder and the predicate walk pick a token once per block with [`with_isa!`] and
//! pass it to every merge and flat unpack, which branch on the token instead of checking the CPU
//! per call. A token's answers are constants, so a walk generic over it compiles to direct kernel
//! calls. [`Runtime`] answers by checking the CPU, for callers that do not hold a token. rANS
//! bitmap decoding and the popcounts check the CPU themselves, once per bitmap.
//!
//! Only this module can make the x86 tokens, and only after checking the CPU (or when the build
//! enables their features, see [`super::x86::features`]): holding one is the proof the `unsafe`
//! kernel calls rely on.

/// A SIMD level the CPU is known to support. See the module docs.
///
/// # Safety
///
/// `unsafe` code calls kernels on the strength of these answers: a method may return `true` only
/// if the CPU has the features it names.
pub(crate) unsafe trait Isa: Copy {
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

// SAFETY: every answer is a check of the CPU.
unsafe impl Isa for Runtime {
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn avx512(self) -> bool {
        super::x86::features().avx512
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn avx2(self) -> bool {
        super::x86::features().avx2
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn popcnt(self) -> bool {
        super::x86::features().popcnt
    }
}

/// No run-time SIMD: scalar kernels, plus NEON where the build enables it.
#[derive(Clone, Copy)]
pub(crate) struct Portable;

// SAFETY: it never answers `true`.
unsafe impl Isa for Portable {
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
        (feats.avx512 && feats.avx2 && feats.popcnt).then_some(Self(()))
    }
}

// SAFETY: `detect` is the only constructor and checks every feature.
#[cfg(target_arch = "x86_64")]
unsafe impl Isa for Avx512 {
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
        (feats.avx2 && feats.popcnt).then_some(Self(()))
    }
}

// SAFETY: `detect` is the only constructor and checks both features.
#[cfg(target_arch = "x86_64")]
unsafe impl Isa for Avx2 {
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
