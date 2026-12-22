// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! `x86_64` runtime-dispatched AVX2 + POPCNT SIMD kernels and CPUID feature detection.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

mod dp;
mod encode;
mod flat;
mod merge;
mod rans;

use core::arch::x86_64::__m256i;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_blendv_epi8;
use core::arch::x86_64::_mm256_broadcastsi128_si256;
use core::arch::x86_64::_mm256_set1_epi8;
use core::arch::x86_64::_mm256_shuffle_epi8;
use core::arch::x86_64::_mm256_slli_epi16;
#[cfg(feature = "std")]
use std::sync::LazyLock;

pub(super) use dp::dp_double_row_avx2;
pub(super) use dp::dp_double_row_triangular_avx2;
pub(super) use dp::dp_sweep_row_avx2;
pub(super) use encode::accumulate_boolean;
pub(super) use encode::accumulate_dominant;
pub(super) use encode::all_bytes_eq_avx2;
pub(super) use encode::find_first_unseen_avx2;
pub(super) use encode::map_bytes_lut_avx2;
pub(super) use encode::map_bytes_lut_bounded_avx2;
pub(super) use encode::pack_64_bytes01_avx2;
pub(super) use encode::pack_bytes01_words_avx2;
pub(super) use encode::pack_eq_bytes_avx2;
pub(super) use encode::partition_mapped_avx2;
pub(super) use encode::partition_ranks_sides_avx2;
pub(super) use encode::popcount_bits_avx2;
pub(super) use encode::popcount_bits_popcnt;
pub(super) use flat::pack_flat_codes_avx2;
pub(super) use flat::unpack_flat_d2_avx2;
pub(super) use flat::unpack_flat_d3_avx2;
pub(super) use flat::unpack_flat_d4_avx2;
pub(super) use flat::unpack_flat_d5_avx2;
pub(super) use flat::unpack_flat_d6_avx2;
pub(super) use flat::unpack_flat_d7_avx2;
pub(super) use flat::unpack_vertical;
pub(super) use merge::merge_cst_cst_avx2;
pub(super) use merge::merge_cst_side_avx2;
pub(super) use merge::merge_cst_side_sparse_avx2;
pub(super) use merge::merge_vec_vec_avx2;
pub(super) use rans::count_pop01238_bytes_avx2;
pub(super) use rans::decode_byte_rans_avx2;
pub(super) use rans::encode_byte_rans_avx2;
pub(super) use rans::reverse_copy_u16_le_avx2;

/// The feature sets the CPU has, as detected at run time.
#[derive(Clone, Copy)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "one flag per runtime-detected feature set"
)]
struct Detected {
    popcnt: bool,
    avx2: bool,
    avx512: bool,
    avx512_vpopcnt: bool,
    avx512_hist: bool,
}

/// Unit tests with `std` turn feature sets off at run time (`DISABLE_AVX512`, `DISABLE_AVX2`) to
/// cover the weaker kernels, so they never take a set as fixed by the build.
const TEST_SWITCHES: bool = cfg!(all(test, feature = "std"));

/// The build enables `POPCNT`.
const STATIC_POPCNT: bool = !TEST_SWITCHES && cfg!(target_feature = "popcnt");

/// The build enables `AVX2`.
const STATIC_AVX2: bool = !TEST_SWITCHES && cfg!(target_feature = "avx2");

/// The build enables every feature of [`X86Features::avx512`].
///
/// `-C target-cpu=icelake-server`, `sapphirerapids` or `znver4` (and newer) qualify;
/// `x86-64-v4` does not, as it lacks `VBMI` and `VBMI2`. A `-C target-feature` list needs
/// `+avx512f,+avx512bw,+avx512dq,+avx512vl,+avx512vbmi,+avx512vbmi2,+bmi2,+popcnt`.
const STATIC_AVX512: bool = !TEST_SWITCHES
    && cfg!(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512dq",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
        target_feature = "avx512vbmi2",
        target_feature = "bmi2",
        target_feature = "popcnt"
    ));

/// The build enables every feature of [`X86Features::avx512_vpopcnt`].
const STATIC_AVX512_VPOPCNT: bool = STATIC_AVX512 && cfg!(target_feature = "avx512vpopcntdq");

/// The build enables every feature of [`X86Features::avx512_hist`].
const STATIC_AVX512_HIST: bool = STATIC_AVX512
    && cfg!(all(
        target_feature = "gfni",
        target_feature = "avx512bitalg"
    ));

/// The kernels' feature sets. Each method answers `true` without detecting anything when the
/// build enables its set (`-C target-cpu` or `-C target-feature`), so the check folds away;
/// otherwise it reads the cached run-time detection.
#[derive(Clone, Copy)]
pub(crate) struct X86Features(());

#[expect(
    clippy::unused_self,
    reason = "a handle, so call sites read `features().avx2()` as they read the fields before"
)]
impl X86Features {
    /// `POPCNT`.
    #[inline]
    pub(crate) fn popcnt(self) -> bool {
        STATIC_POPCNT || detected().popcnt
    }

    /// `AVX2`.
    #[inline]
    pub(crate) fn avx2(self) -> bool {
        STATIC_AVX2 || detected().avx2
    }

    /// `AVX-512` `F`, `BW`, `DQ`, `VL`, `VBMI` and `VBMI2`, plus `BMI2` and `POPCNT`: everything
    /// the kernels in `x86_512` use.
    #[inline]
    pub(crate) fn avx512(self) -> bool {
        STATIC_AVX512 || detected().avx512
    }

    /// [`Self::avx512`] plus `AVX512_VPOPCNTDQ`.
    #[inline]
    pub(crate) fn avx512_vpopcnt(self) -> bool {
        STATIC_AVX512_VPOPCNT || detected().avx512_vpopcnt
    }

    /// [`Self::avx512`] plus `GFNI` and `AVX512_BITALG`, for the positional histogram.
    #[inline]
    pub(crate) fn avx512_hist(self) -> bool {
        STATIC_AVX512_HIST || detected().avx512_hist
    }
}

#[cfg(feature = "std")]
static X86_FEATURES: LazyLock<Detected> = LazyLock::new(|| {
    let popcnt = std::arch::is_x86_feature_detected!("popcnt");
    let avx2 = std::arch::is_x86_feature_detected!("avx2");
    let avx512 = std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx512vbmi")
        && std::arch::is_x86_feature_detected!("avx512vbmi2")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("bmi2")
        && popcnt;
    Detected {
        popcnt,
        avx2,
        avx512,
        avx512_vpopcnt: avx512 && std::arch::is_x86_feature_detected!("avx512vpopcntdq"),
        avx512_hist: avx512
            && std::arch::is_x86_feature_detected!("gfni")
            && std::arch::is_x86_feature_detected!("avx512bitalg"),
    }
});

#[cfg(all(test, feature = "std"))]
std::thread_local! {
    /// Lets tests run the `AVX2` kernels on a machine that also has `AVX-512`.
    pub(super) static DISABLE_AVX512: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    /// Lets tests fall back past `AVX2` to scalar paths.
    pub(super) static DISABLE_AVX2: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

/// The kernels' feature sets.
#[inline]
pub(crate) fn features() -> X86Features {
    X86Features(())
}

#[inline]
fn detected() -> Detected {
    #[cfg(feature = "std")]
    {
        #[cfg(test)]
        {
            let mut feats = *X86_FEATURES;
            if DISABLE_AVX512.with(core::cell::Cell::get) {
                feats.avx512 = false;
                feats.avx512_vpopcnt = false;
                feats.avx512_hist = false;
            }
            if DISABLE_AVX2.with(core::cell::Cell::get) {
                feats.avx2 = false;
            }
            feats
        }
        #[cfg(not(test))]
        *X86_FEATURES
    }
    #[cfg(not(feature = "std"))]
    {
        cpuid_features()
    }
}

/// Detects the kernels' feature sets with `CPUID` and `XGETBV`, for `no_std` builds where
/// `is_x86_feature_detected!` is unavailable. The result is cached after the first call.
#[cfg(not(feature = "std"))]
#[inline]
fn cpuid_features() -> Detected {
    use core::sync::atomic::AtomicUsize;
    use core::sync::atomic::Ordering;

    static BITS: AtomicUsize = AtomicUsize::new(0);
    let mut bits = BITS.load(Ordering::Relaxed);
    if bits == 0 {
        bits = detect_bits() | 1;
        BITS.store(bits, Ordering::Relaxed);
    }
    let has = |b: usize| bits & b != 0;
    Detected {
        popcnt: has(POPCNT),
        avx2: has(AVX2),
        avx512: has(AVX512),
        avx512_vpopcnt: has(AVX512) && has(VPOPCNT),
        avx512_hist: has(AVX512) && has(HIST),
    }
}

#[cfg(not(feature = "std"))]
const POPCNT: usize = 1 << 1;
#[cfg(not(feature = "std"))]
const AVX2: usize = 1 << 2;
#[cfg(not(feature = "std"))]
const AVX512: usize = 1 << 3;
#[cfg(not(feature = "std"))]
const VPOPCNT: usize = 1 << 4;
#[cfg(not(feature = "std"))]
const HIST: usize = 1 << 5;

/// Reads `CPUID` leaves 1 and 7 and, when the OS enables `XSAVE`, the register state it saves
/// (`XCR0`): a vector extension is usable only if the OS saves its registers.
#[cfg(not(feature = "std"))]
#[cold]
#[inline(never)]
fn detect_bits() -> usize {
    use core::arch::x86_64::__cpuid_count;
    use core::arch::x86_64::CpuidResult;

    // `__cpuid_count` is safe from Rust 1.94 on, but unsafe at the crate's MSRV.
    #[allow(unused_unsafe, reason = "`__cpuid_count` is unsafe before Rust 1.94")]
    // SAFETY: every x86_64 CPU implements `CPUID`.
    let cpuid = |leaf: u32, sub_leaf: u32| unsafe { __cpuid_count(leaf, sub_leaf) };
    let bit = |reg: u32, n: u32| reg >> n & 1 != 0;
    let max_leaf = cpuid(0, 0).eax;
    let leaf1 = cpuid(1, 0);
    let leaf7 = if max_leaf >= 7 {
        cpuid(7, 0)
    } else {
        CpuidResult {
            eax: 0,
            ebx: 0,
            ecx: 0,
            edx: 0,
        }
    };
    let xcr0 = if bit(leaf1.ecx, 27) {
        // SAFETY: CPUID.1:ECX.OSXSAVE[bit 27] says the OS enabled `XGETBV`.
        unsafe { xgetbv0() }
    } else {
        0
    };
    let os_avx = xcr0 & 0b110 == 0b110;
    let os_avx512 = os_avx && xcr0 & 0b1110_0000 == 0b1110_0000;

    let popcnt = bit(leaf1.ecx, 23);
    let avx2 = os_avx && bit(leaf1.ecx, 28) && bit(leaf7.ebx, 5);
    let bmi2 = bit(leaf7.ebx, 8);
    let avx512 = os_avx512
        && avx2
        && popcnt
        && bmi2
        && bit(leaf7.ebx, 16) // avx512f
        && bit(leaf7.ebx, 17) // avx512dq
        && bit(leaf7.ebx, 30) // avx512bw
        && bit(leaf7.ebx, 31) // avx512vl
        && bit(leaf7.ecx, 1) // avx512vbmi
        && bit(leaf7.ecx, 6); // avx512vbmi2
    let mut bits = 0;
    if popcnt {
        bits |= POPCNT;
    }
    if avx2 {
        bits |= AVX2;
    }
    if avx512 {
        bits |= AVX512;
    }
    if bit(leaf7.ecx, 14) {
        bits |= VPOPCNT;
    }
    if bit(leaf7.ecx, 8) && bit(leaf7.ecx, 12) {
        bits |= HIST; // gfni and avx512bitalg
    }
    bits
}

/// # Safety
/// The OS must have enabled `XGETBV` (`CPUID.1:ECX.OSXSAVE`).
#[cfg(not(feature = "std"))]
#[target_feature(enable = "xsave")]
unsafe fn xgetbv0() -> u64 {
    // SAFETY: the caller checked OSXSAVE.
    unsafe { core::arch::x86_64::_xgetbv(0) }
}

/// Broadcasts the 16-byte rows of a `K * 16`-entry table to both 128-bit lanes, for
/// [`lut_avx2`].
#[inline]
#[target_feature(enable = "avx2")]
fn lut_rows_avx2<const K: usize>(table: &[u8]) -> [__m256i; K] {
    core::array::from_fn(|k| {
        let row: &[u8; 16] = table[16 * k..16 * k + 16]
            .try_into()
            .unwrap_or_else(|_| unreachable!("a 16-byte row"));
        // SAFETY: `row` is 16 readable bytes.
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(row.as_ptr().cast()) })
    })
}

/// Looks up every byte of `idx` in a `K * 16`-entry table (`K` in `{1, 2, 4, 8, 16}`): a
/// `VPSHUFB` per 16-entry row on the low four bits, then a tree of `VPBLENDVB` on bits 4 and up.
/// Bytes of `idx` must be below `K * 16` unless the caller overwrites out-of-range lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn lut_avx2<const K: usize>(rows: &[__m256i; K], idx: __m256i) -> __m256i {
    debug_assert!(matches!(K, 1 | 2 | 4 | 8 | 16));
    // When `K < 16`, in-range bytes of `idx` are `< 128` (MSB clear) so `VPSHUFB` already masks
    // to the low 4 bits; only `K == 16` needs `AND 0x0F` to clear bit 7.
    let lo = if K < 16 {
        idx
    } else {
        _mm256_and_si256(idx, _mm256_set1_epi8(0x0F))
    };
    let mut v: [__m256i; K] = core::array::from_fn(|k| _mm256_shuffle_epi8(rows[k], lo));
    // `VPBLENDVB` selects on each byte's top bit, so shift bit `b` of each byte up to bit 7.
    // A 16-bit shift is fine: the bits that cross from the low byte land below bit 7.
    let mut width = K;
    let mut shift = 3;
    while width > 1 {
        let sel = match shift {
            3 => _mm256_slli_epi16::<3>(idx),
            2 => _mm256_slli_epi16::<2>(idx),
            1 => _mm256_slli_epi16::<1>(idx),
            _ => idx,
        };
        for i in 0..width / 2 {
            v[i] = _mm256_blendv_epi8(v[2 * i], v[2 * i + 1], sel);
        }
        width /= 2;
        shift -= 1;
    }
    v[0]
}
