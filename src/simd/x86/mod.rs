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
mod encode_spine;
mod flat;
mod leaf;
mod merge;
mod rans;

use core::arch::x86_64::__m256i;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_blendv_epi8;
use core::arch::x86_64::_mm256_broadcastsi128_si256;
use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_set1_epi8;
use core::arch::x86_64::_mm256_shuffle_epi8;
use core::arch::x86_64::_mm256_slli_epi16;
use core::arch::x86_64::_mm256_storeu_si256;
#[cfg(feature = "std")]
use std::sync::LazyLock;

pub(super) use dp::dp_double_row_avx2;
pub(super) use dp::dp_double_row_triangular_avx2;
pub(super) use dp::dp_sweep_row_avx2;
pub(super) use encode::accumulate_boolean;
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
pub(super) use encode_spine::encode_spine_bits_fast;
pub(super) use flat::pack_flat_codes_avx2;
pub(super) use flat::unpack_flat_d2_avx2;
pub(super) use flat::unpack_flat_d3_avx2;
pub(super) use flat::unpack_flat_d4_avx2;
pub(super) use flat::unpack_flat_d5_avx2;
pub(super) use flat::unpack_flat_d6_avx2;
pub(super) use flat::unpack_flat_d7_avx2;
pub(super) use leaf::partition_leaf_child_avx2;
pub(super) use merge::merge_cst_cst_avx2;
pub(super) use merge::merge_cst_side_avx2;
pub(super) use merge::merge_cst_side_sparse_avx2;
pub(super) use merge::merge_vec_vec_avx2;
pub(super) use rans::count_pop01238_bytes_avx2;
pub(super) use rans::decode_byte_rans_avx2;
pub(super) use rans::encode_byte_rans_avx2;
pub(super) use rans::reverse_copy_u16_le_avx2;

#[derive(Clone, Copy)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "one flag per runtime-detected feature set"
)]
pub(crate) struct X86Features {
    pub(crate) popcnt: bool,
    pub(crate) avx2: bool,
    /// `BMI2` on CPUs with single-cycle `PDEP`/`PEXT` (Intel and AMD Zen 3+).
    pub(crate) fast_pdep: bool,
    /// `AVX-512` `F`, `BW`, `DQ`, `VL`, `VBMI` and `VBMI2`, plus `BMI2` and `POPCNT`: everything
    /// the kernels in `x86_512` use.
    pub(crate) avx512: bool,
    /// `avx512` plus `AVX512_VPOPCNTDQ`.
    pub(crate) avx512_vpopcnt: bool,
    /// `avx512` plus `GFNI` and `AVX512_BITALG`, for the positional histogram.
    pub(crate) avx512_hist: bool,
}

#[cfg(feature = "std")]
static X86_FEATURES: LazyLock<X86Features> = LazyLock::new(|| {
    let popcnt = std::arch::is_x86_feature_detected!("popcnt");
    let avx2 = std::arch::is_x86_feature_detected!("avx2");
    let fast_pdep = std::arch::is_x86_feature_detected!("bmi2") && fast_pdep_cpu();
    let avx512 = std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx512vbmi")
        && std::arch::is_x86_feature_detected!("avx512vbmi2")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("bmi2")
        && popcnt;
    X86Features {
        popcnt,
        avx2,
        fast_pdep,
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

#[inline]
pub(crate) fn features() -> X86Features {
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
fn cpuid_features() -> X86Features {
    use core::sync::atomic::AtomicUsize;
    use core::sync::atomic::Ordering;

    static BITS: AtomicUsize = AtomicUsize::new(0);
    let mut bits = BITS.load(Ordering::Relaxed);
    if bits == 0 {
        bits = detect_bits() | 1;
        BITS.store(bits, Ordering::Relaxed);
    }
    let has = |b: usize| bits & b != 0;
    X86Features {
        popcnt: has(POPCNT),
        avx2: has(AVX2),
        fast_pdep: has(FAST_PDEP),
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
#[cfg(not(feature = "std"))]
const FAST_PDEP: usize = 1 << 6;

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
    let root = cpuid(0, 0);
    let max_leaf = root.eax;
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
    if bmi2 && pdep_cpu_policy([root.ebx, root.edx, root.ecx], leaf1.eax) {
        bits |= FAST_PDEP;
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

/// Writes `map_out(src[i])` to `dst[i]`, compiled with `AVX2` so the widening and narrowing
/// loops vectorize. `dst` and `src` have equal lengths.
///
/// # Safety
///
/// The CPU supports `AVX2`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn map_into<In: Copy + Into<u64>, Out, F: Fn(u64) -> Out>(
    dst: &mut [core::mem::MaybeUninit<Out>],
    src: &[In],
    map_out: F,
) {
    for (d, &s) in dst.iter_mut().zip(src) {
        d.write(map_out(s.into()));
    }
}

/// Moves an overlapping PH body toward the start of its allocation.
///
/// # Safety
/// CPU supports avx2; both pointers share provenance over an allocation, source covers
/// `len` initialized bytes, destination covers `len` writable bytes, and dst <= src.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn shift_ph_body_left(src: *const u8, dst: *mut u8, len: usize) {
    let mut i = 0;
    // SAFETY: Complete vector batches stay in bounds. All source bytes in first batch
    // are loaded before its overlapping stores; stores cannot reach the next batch.
    unsafe {
        while i + 128 <= len {
            let first = _mm256_loadu_si256(src.add(i).cast());
            let second = _mm256_loadu_si256(src.add(i + 32).cast());
            let third = _mm256_loadu_si256(src.add(i + 64).cast());
            let fourth = _mm256_loadu_si256(src.add(i + 96).cast());
            _mm256_storeu_si256(dst.add(i).cast(), first);
            _mm256_storeu_si256(dst.add(i + 32).cast(), second);
            _mm256_storeu_si256(dst.add(i + 64).cast(), third);
            _mm256_storeu_si256(dst.add(i + 96).cast(), fourth);
            i += 128;
        }
        while i + 32 <= len {
            let v = _mm256_loadu_si256(src.add(i).cast());
            _mm256_storeu_si256(dst.add(i).cast(), v);
            i += 32;
        }
        core::ptr::copy(src.add(i), dst.add(i), len - i);
    }
}

fn pdep_cpu_policy(vendor: [u32; 3], signature: u32) -> bool {
    const INTEL: [u32; 3] = [0x756e_6547, 0x4965_6e69, 0x6c65_746e];
    const AMD: [u32; 3] = [0x6874_7541, 0x6974_6e65, 0x444d_4163];
    if vendor == INTEL {
        return true;
    }
    let base = (signature >> 8) & 15;
    let family = base
        + if base == 15 {
            (signature >> 20) & 255
        } else {
            0
        };
    vendor == AMD && family >= 0x19
}

#[cfg(feature = "std")]
fn fast_pdep_cpu() -> bool {
    use core::arch::x86_64::__cpuid_count;

    #[allow(unused_unsafe, reason = "`__cpuid_count` is unsafe before Rust 1.94")]
    // SAFETY: Every x86_64 CPU provides these CPUID leaves.
    let (root, leaf1) = unsafe { (__cpuid_count(0, 0), __cpuid_count(1, 0)) };
    pdep_cpu_policy([root.ebx, root.edx, root.ecx], leaf1.eax)
}

#[cfg(test)]
#[test]
fn pdep_cpu_policy_keeps_older_amd_and_unknown_vendors_on_shuffles() {
    let intel = [0x756e_6547, 0x4965_6e69, 0x6c65_746e];
    let amd = [0x6874_7541, 0x6974_6e65, 0x444d_4163];
    assert!(pdep_cpu_policy(intel, 6 << 8));
    for family in [0x15u32, 0x17, 0x18, 0x19, 0x1a] {
        let signature = 0xf00 | ((family - 0xf) << 20);
        assert_eq!(pdep_cpu_policy(amd, signature), family >= 0x19);
    }
    assert!(!pdep_cpu_policy([0, 0, 0], 0x00a0_0f00));
}
