// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! The kernel each `x86_64` level runs, for every op that takes a [`Level`].
//!
//! Each function here is called only from its op in `simd/mod.rs`, which checks the bounds the
//! kernels rely on. Each `unsafe` block calls kernels whose target features the level guarantees;
//! only [`level`] can make a [`Level`].
//!
//! The kernels: `AVX2` with `POPCNT` in `x86`, and in `x86_512` `AVX-512` (`VPEXPANDB`,
//! `VPCOMPRESSB`, `VPMULTISHIFTQB`, `VPERMI2B`, gather rANS) plus `VPOPCNTQ` and the
//! `GFNI`+`BITALG` histogram at the Ice Lake level.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use super::Unmasked;
use super::x86;
use super::x86_512;
use super::x86_512_encode_spine;
use super::x86_dp;
use super::x86_encode_spine;

/// The kernel set a call may use. Only [`level`] makes one, so holding one proves the CPU
/// supports it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Level {
    kind: Kind,
    /// The CPU has `BMI2` and runs `PEXT` at full speed: every `BMI2` CPU but AMD before Zen 3.
    fast_pext: bool,
}

/// The best kernel set this CPU can run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
enum Kind {
    /// Portable code only.
    Scalar = 1,
    /// `AVX2` plus `POPCNT`.
    Avx2 = 2,
    /// The `AVX-512` set every `x86_512` kernel may use (`F`, `BW`, `DQ`, `VL`, `VBMI`, `VBMI2`,
    /// plus `AVX2`, `BMI2` and `POPCNT`).
    Avx512 = 3,
    /// [`Kind::Avx512`] plus the Ice Lake extensions `VPOPCNTDQ`, `GFNI` and `BITALG`.
    Avx512Ice = 4,
}

/// The level this build guarantees through its compile-time target features. Tests and the offline
/// oracle keep every level reachable so they can cap it.
const FLOOR: Kind = if cfg!(all(any(test, feature = "oracle"), feature = "std")) {
    Kind::Scalar
} else if cfg!(all(
    target_feature = "avx2",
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
    Kind::Avx512Ice
} else if cfg!(all(
    target_feature = "avx2",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl",
    target_feature = "avx512vbmi",
    target_feature = "avx512vbmi2",
    target_feature = "avx512dq",
    target_feature = "bmi2",
    target_feature = "popcnt",
)) {
    Kind::Avx512
} else if cfg!(all(target_feature = "avx2", target_feature = "popcnt")) {
    Kind::Avx2
} else {
    Kind::Scalar
};

impl Level {
    /// The level to `match` on: never below [`FLOOR`]. The compiler drops the arms a build cannot
    /// take, and folds the whole `match` when the build guarantees the top level. In a baseline
    /// build this is a no-op.
    #[inline]
    fn get(self) -> Kind {
        if (self.kind as u8) < (FLOOR as u8) {
            FLOOR
        } else {
            self.kind
        }
    }
}

/// Returns this CPU's level: a constant when the build guarantees the top level, otherwise one
/// relaxed atomic load after the first call. Tests that cap the level see the lower one.
#[inline]
pub(crate) fn level() -> Level {
    let lvl = detected();
    #[cfg(all(any(test, feature = "oracle"), feature = "std"))]
    let lvl = Level {
        kind: level_caps::cap(lvl.kind),
        ..lvl
    };
    lvl
}

#[inline]
fn detected() -> Level {
    use core::sync::atomic::AtomicU8;
    use core::sync::atomic::Ordering::Relaxed;

    /// `0` until detected, then the [`Kind`] in bits `0..3` and `fast_pext` in bit `3`.
    static CACHE: AtomicU8 = AtomicU8::new(0);
    if matches!(FLOOR, Kind::Avx512Ice) {
        // `PEXT` is slow only on AMD before Zen 3, and AMD's first AVX-512 CPU is Zen 4.
        return Level {
            kind: FLOOR,
            fast_pext: true,
        };
    }
    let bits = match CACHE.load(Relaxed) {
        0 => {
            let kind = detect_kind();
            let fast = kind != Kind::Scalar && x86_encode_spine::detect_fast_pext();
            let bits = kind as u8 | u8::from(fast) << 3;
            CACHE.store(bits, Relaxed);
            bits
        }
        bits => bits,
    };
    Level {
        kind: match bits & 7 {
            1 => Kind::Scalar,
            2 => Kind::Avx2,
            3 => Kind::Avx512,
            _ => Kind::Avx512Ice,
        },
        fast_pext: bits & 8 != 0,
    }
}

// The kernels' feature sets. `cpufeatures` reads `CPUID` and, for vector extensions, checks that
// the OS saves their registers (`XGETBV`), so detection works without `std`. Each set is cached
// after its first check, and a set the build already enables needs no runtime check.
cpufeatures::new!(cpu_avx2, "avx2", "popcnt");
// Everything the kernels in `x86_512` use.
cpufeatures::new!(
    cpu_avx512,
    "avx2",
    "avx512f",
    "avx512bw",
    "avx512vl",
    "avx512vbmi",
    "avx512vbmi2",
    "avx512dq",
    "bmi2",
    "popcnt"
);
// `cpu_avx512` plus `VPOPCNTDQ` and the `GFNI` + `BITALG` histogram.
cpufeatures::new!(cpu_avx512_ice, "avx512vpopcntdq", "gfni", "avx512bitalg");

fn detect_kind() -> Kind {
    if cpu_avx512::get() {
        if cpu_avx512_ice::get() {
            Kind::Avx512Ice
        } else {
            Kind::Avx512
        }
    } else if cpu_avx2::get() {
        Kind::Avx2
    } else {
        Kind::Scalar
    }
}

pub(super) fn popcount_bits(lvl: Level, bm: &[u8], bit_len: usize) -> usize {
    // SAFETY: see the module docs.
    unsafe {
        match lvl.get() {
            Kind::Scalar => super::popcount_bits_scalar(bm, bit_len),
            Kind::Avx2 | Kind::Avx512 if bit_len >= 512 => x86::popcount_bits_avx2(bm, bit_len),
            Kind::Avx2 | Kind::Avx512 => x86::popcount_bits_popcnt(bm, bit_len),
            Kind::Avx512Ice => x86_512::popcount_bits_ice(bm, bit_len),
        }
    }
}

pub(super) fn rank_before(lvl: Level, bm: &[u8], pos: usize) -> usize {
    // SAFETY: see the module docs.
    unsafe {
        match lvl.get() {
            Kind::Scalar => super::popcount_bits_scalar(bm, pos),
            Kind::Avx2 | Kind::Avx512 if pos >= 512 => x86::popcount_bits_avx2(bm, pos),
            Kind::Avx2 | Kind::Avx512 => x86::popcount_bits_popcnt(bm, pos),
            Kind::Avx512Ice => x86_512::popcount_bits_ice(bm, pos),
        }
    }
}

pub(super) fn all_bytes_eq(lvl: Level, bytes: &[u8], expected: u8) -> bool {
    // SAFETY: see the module docs.
    unsafe {
        match lvl.get() {
            Kind::Avx512 | Kind::Avx512Ice => all_bytes_eq_at_512(bytes, expected),
            Kind::Avx2 => all_bytes_eq_at_avx2(bytes, expected),
            Kind::Scalar => super::all_bytes_eq_scalar(bytes, expected),
        }
    }
}

/// # Safety
/// The CPU supports AVX2.
unsafe fn all_bytes_eq_at_avx2(bytes: &[u8], expected: u8) -> bool {
    if bytes.len() >= 32 {
        // SAFETY: the caller's contract.
        unsafe { x86::all_bytes_eq_avx2(bytes, expected) }
    } else {
        super::all_bytes_eq_scalar(bytes, expected)
    }
}

/// # Safety
/// The CPU supports the [`Kind::Avx512`] set.
unsafe fn all_bytes_eq_at_512(bytes: &[u8], expected: u8) -> bool {
    // SAFETY: the caller's contract; the AVX-512 set includes AVX2.
    unsafe {
        if bytes.len() >= 64 {
            x86_512::all_bytes_eq_avx512(bytes, expected)
        } else {
            all_bytes_eq_at_avx2(bytes, expected)
        }
    }
}

/// # Safety
/// The CPU supports AVX2.
unsafe fn find_first_unseen_at_avx2(bytes: &[u8], seen_bits: &[u8; 32]) -> Option<usize> {
    if bytes.len() >= 64 {
        // SAFETY: the caller's contract.
        unsafe { x86::find_first_unseen_avx2(bytes, seen_bits) }
    } else {
        super::find_first_unseen_scalar(bytes, seen_bits)
    }
}

pub(super) fn patch_unseen_counts(lvl: Level, bytes: &[u8], counts: &mut [u64; 256]) {
    use super::patch_unseen_counts_with as with;
    // SAFETY: see the module docs.
    unsafe {
        match lvl.get() {
            Kind::Avx512 | Kind::Avx512Ice => with(
                bytes,
                counts,
                |b, e| all_bytes_eq_at_512(b, e),
                |b, s| find_first_unseen_at_avx2(b, s),
            ),
            Kind::Avx2 => with(
                bytes,
                counts,
                |b, e| all_bytes_eq_at_avx2(b, e),
                |b, s| find_first_unseen_at_avx2(b, s),
            ),
            Kind::Scalar => with(
                bytes,
                counts,
                super::all_bytes_eq_scalar,
                super::find_first_unseen_scalar,
            ),
        }
    }
}

pub(super) fn all_bytes_covered(lvl: Level, bytes: &[u8], lens: &[u8; 256]) -> bool {
    use super::all_bytes_covered_with as with;
    // SAFETY: see the module docs.
    unsafe {
        match lvl.get() {
            Kind::Avx512 | Kind::Avx512Ice => with(
                bytes,
                lens,
                |b, e| all_bytes_eq_at_512(b, e),
                |b, s| find_first_unseen_at_avx2(b, s),
            ),
            Kind::Avx2 => with(
                bytes,
                lens,
                |b, e| all_bytes_eq_at_avx2(b, e),
                |b, s| find_first_unseen_at_avx2(b, s),
            ),
            Kind::Scalar => with(
                bytes,
                lens,
                super::all_bytes_eq_scalar,
                super::find_first_unseen_scalar,
            ),
        }
    }
}

pub(super) fn pack_eq_bytes(lvl: Level, src: &[u8], target_sym: u8, bm: &mut [u8]) -> usize {
    // SAFETY: see the module docs.
    unsafe {
        match lvl.get() {
            Kind::Avx2 if src.len() >= 32 => x86::pack_eq_bytes_avx2(src, target_sym, bm),
            Kind::Scalar | Kind::Avx2 => super::pack_eq_bytes_scalar(src, target_sym, bm),
            Kind::Avx512 | Kind::Avx512Ice => x86_512::pack_eq_bytes_avx512(src, target_sym, bm),
        }
    }
}

pub(super) fn encode_spine_available(lvl: Level) -> bool {
    match lvl.get() {
        Kind::Scalar => false,
        Kind::Avx2 | Kind::Avx512 | Kind::Avx512Ice => lvl.fast_pext,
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
    // SAFETY: see the module docs; `fast_pext` implies `BMI2`, and the borrows are disjoint.
    unsafe {
        match lvl.get() {
            Kind::Scalar => None,
            Kind::Avx2 | Kind::Avx512 | Kind::Avx512Ice if !lvl.fast_pext => None,
            Kind::Avx2 if root_right => Some(x86_encode_spine::encode_spine_bits_fast::<true>(
                src, leaves, out, stride,
            )),
            Kind::Avx2 => Some(x86_encode_spine::encode_spine_bits_fast::<false>(
                src, leaves, out, stride,
            )),
            Kind::Avx512 => {
                let len = encode_spine_bits_512(src, leaves, root_right, out, stride);
                let ones = &out[stride..stride + len.div_ceil(8)];
                Some((len, x86::popcount_bits_avx2(ones, len)))
            }
            Kind::Avx512Ice => {
                let len = encode_spine_bits_512(src, leaves, root_right, out, stride);
                let ones = &out[stride..stride + len.div_ceil(8)];
                Some((len, x86_512::popcount_bits_ice(ones, len)))
            }
        }
    }
}

/// # Safety
/// The CPU must support the [`Kind::Avx512`] set.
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
        Kind::Scalar | Kind::Avx2 => has_vec_vec,
        // AVX-512 masks its loads.
        Kind::Avx512 | Kind::Avx512Ice => false,
    }
}

pub(super) fn fused_root_available(lvl: Level) -> bool {
    match lvl.get() {
        Kind::Scalar | Kind::Avx2 => false,
        Kind::Avx512 | Kind::Avx512Ice => true,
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
            Kind::Scalar | Kind::Avx2 => unreachable!("checked by fused_root_available"),
            Kind::Avx512 => x86::popcount_bits_avx2(bitmap, out.len()),
            Kind::Avx512Ice => x86_512::popcount_bits_ice(bitmap, out.len()),
        };
        if count == right.len() {
            x86_512::fused::merge_flat4_avx512(bitmap, packed, symbols, right, out);
        }
        count
    }
}

pub(super) fn merge_stacked(
    lvl: Level,
    root: &[u8],
    child: &[u8],
    streams: &[u8],
    right_len: usize,
    last_len: usize,
    out: &mut [u8],
) -> Result<(), (usize, usize)> {
    match lvl.get() {
        Kind::Scalar | Kind::Avx2 => unreachable!("checked by fused_root_available"),
        // SAFETY: see the module docs, and `simd::merge_stacked` asserted the bounds.
        Kind::Avx512 | Kind::Avx512Ice => unsafe {
            x86_512::fused::merge_stacked(root, child, streams, right_len, last_len, out)
        },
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
    // SAFETY: see the module docs, plus the caller's contract.
    unsafe {
        match lvl.get() {
            Kind::Avx512 | Kind::Avx512Ice => {
                x86_512::merge_vec_vec_avx512(bm, k, l_base, l_len, r_base, r_len, out_ptr)
            }
            Kind::Avx2 if l_len >= 16 && r_len >= 16 => {
                x86::merge_vec_vec_avx2(bm, k, l_base, l_len, r_base, r_len, out_ptr)
            }
            Kind::Scalar | Kind::Avx2 => {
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
    // SAFETY: see the module docs, plus the caller's contract.
    unsafe {
        match lvl.get() {
            Kind::Avx512 | Kind::Avx512Ice => {
                x86_512::merge_cst_side_avx512::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr)
            }
            // The branch per bitmap word pays off only at very low density on AVX2; moderately
            // sparse nodes keep the unrolled dense loop.
            Kind::Avx2 if vector_count.saturating_mul(64) < k && k >= 256 => {
                x86::merge_cst_side_sparse_avx2::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr)
            }
            Kind::Avx2 if v_len >= 16 || k >= 64 => {
                x86::merge_cst_side_avx2::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr)
            }
            Kind::Scalar | Kind::Avx2 => super::merge_cst_side_tail_raw::<INVERT>(
                bm, 0, k, cst_sym, v_base, 0, v_len, out_ptr,
            ),
        }
    }
}

pub(super) fn merge_cst_cst(lvl: Level, bm: &[u8], k: usize, cst0: u8, cst1: u8, out: &mut [u8]) {
    // SAFETY: see the module docs. `out.len() == k`.
    unsafe {
        match lvl.get() {
            Kind::Avx512 | Kind::Avx512Ice => {
                x86_512::merge_cst_cst_avx512(bm, k, cst0, cst1, out.as_mut_ptr());
            }
            Kind::Avx2 => x86::merge_cst_cst_avx2(bm, k, cst0, cst1, out),
            Kind::Scalar => super::merge_cst_cst_scalar(bm, k, cst0, cst1, out),
        }
    }
}

pub(super) fn unpack_vertical_tiles(
    lvl: Level,
    depth: u8,
    src: &[u8],
    lut: &[u8; 256],
    out: &mut [u8],
) {
    // SAFETY: see the module docs.
    unsafe {
        match lvl.get() {
            Kind::Avx512 | Kind::Avx512Ice => match depth {
                2 => x86_512::unpack_vertical::<2>(src, lut, out),
                3 => x86_512::unpack_vertical::<3>(src, lut, out),
                4 => x86_512::unpack_vertical::<4>(src, lut, out),
                5 => x86_512::unpack_vertical::<5>(src, lut, out),
                6 => x86_512::unpack_vertical::<6>(src, lut, out),
                7 => x86_512::unpack_vertical::<7>(src, lut, out),
                _ => unreachable!("invalid vertical flat depth {depth}"),
            },
            // The AVX2 lookup broadcasts K rows of 16 symbols for D-bit codes.
            Kind::Avx2 => match depth {
                2 => x86::unpack_vertical::<2, 1>(src, lut, out),
                3 => x86::unpack_vertical::<3, 1>(src, lut, out),
                4 => x86::unpack_vertical::<4, 1>(src, lut, out),
                5 => x86::unpack_vertical::<5, 2>(src, lut, out),
                6 => x86::unpack_vertical::<6, 4>(src, lut, out),
                7 => x86::unpack_vertical::<7, 8>(src, lut, out),
                _ => unreachable!("invalid vertical flat depth {depth}"),
            },
            Kind::Scalar => super::unpack_vertical_tiles_scalar(depth, src, lut, out),
        }
    }
}

pub(super) fn unpack_flat_codes(
    lvl: Level,
    d: u8,
    n: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    out: &mut [u8],
) {
    let c2s_64 = &c2s.as_chunks::<64>().0[0];
    let dst = out.as_mut_ptr();
    // SAFETY: see the module docs. `d in 2..=7`, `out.len() == n` and `packed` covers `n` codes.
    unsafe {
        match lvl.get() {
            Kind::Avx512 | Kind::Avx512Ice => match d {
                2 => x86_512::unpack_flat_avx512::<2>(n, packed, c2s, dst),
                3 => x86_512::unpack_flat_avx512::<3>(n, packed, c2s, dst),
                4 => x86_512::unpack_flat_d4_avx512(n, packed, c2s_64, dst),
                5 => x86_512::unpack_flat_avx512::<5>(n, packed, c2s, dst),
                6 => x86_512::unpack_flat_avx512::<6>(n, packed, c2s, dst),
                7 => x86_512::unpack_flat_avx512::<7>(n, packed, c2s, dst),
                _ => unreachable!("invalid flat subtree depth {d}"),
            },
            Kind::Avx2 => match d {
                2 if n >= 16 => x86::unpack_flat_d2_avx2(n, packed, c2s_64, out),
                3 if n >= 32 => x86::unpack_flat_d3_avx2(n, packed, c2s_64, out),
                4 if n >= 16 => x86::unpack_flat_d4_avx2(n, packed, c2s_64, out),
                5 if n >= 16 => x86::unpack_flat_d5_avx2(n, packed, c2s_64, out),
                6 if n >= 16 => x86::unpack_flat_d6_avx2(n, packed, c2s_64, out),
                7 => x86::unpack_flat_d7_avx2(n, packed, c2s, out),
                _ => super::unpack_flat_scalar(d, n, packed, c2s, out),
            },
            Kind::Scalar => super::unpack_flat_scalar(d, n, packed, c2s, out),
        }
    }
}

/// `dst.len() == src.len()`; with `CHECK_FF`, `lut` past `max_sym` is `0xFF`.
pub(super) fn map_bytes_lut<const CHECK_FF: bool>(
    lvl: Level,
    src: &[u8],
    lut: &[u8; 256],
    max_sym: u8,
    dst: &mut [u8],
) -> bool {
    // SAFETY: see the module docs, plus the contract above.
    unsafe {
        match lvl.get() {
            Kind::Avx512 | Kind::Avx512Ice if max_sym == u8::MAX => {
                x86_512::map_bytes_lut_avx512::<CHECK_FF>(src, lut, dst)
            }
            Kind::Avx512 | Kind::Avx512Ice => {
                x86_512::map_bytes_lut_bounded_avx512::<CHECK_FF>(src, lut, max_sym, dst)
            }
            Kind::Avx2 if max_sym == u8::MAX && src.len() >= 64 => {
                x86::map_bytes_lut_avx2::<CHECK_FF>(src, lut, dst)
            }
            Kind::Avx2 if src.len() >= 32 => {
                x86::map_bytes_lut_bounded_avx2::<CHECK_FF>(src, lut, max_sym, dst)
            }
            Kind::Scalar | Kind::Avx2 => super::map_bytes_lut_scalar::<CHECK_FF>(src, lut, dst),
        }
    }
}

pub(super) fn try_encode_flat_root(
    lvl: Level,
    _d: u8,
    _symbols: &[u8],
    _sym_to_rank: &[u8; 256],
    _has_all_256: bool,
    _dst: &mut Vec<u8>,
) -> Option<bool> {
    match lvl.get() {
        Kind::Scalar | Kind::Avx2 | Kind::Avx512 | Kind::Avx512Ice => None,
    }
}

/// Packs a SIMD prefix of `ranks` as `d`-bit codes into `out_ptr` and returns its length, a
/// multiple of 8 (`0` when no kernel applies).
///
/// # Safety
/// `d in 2..=8` and `out_ptr` holds `cap >= ceil(ranks.len() * d / 8) + 16` writable bytes.
pub(super) unsafe fn pack_flat_codes_prefix(
    lvl: Level,
    d: u8,
    ranks: &[u8],
    base_rank: u8,
    out_ptr: *mut u8,
    cap: usize,
) -> usize {
    let len = ranks.len();
    // SAFETY: see the module docs, plus the caller's contract.
    unsafe {
        match lvl.get() {
            Kind::Avx512 | Kind::Avx512Ice if len >= 64 => {
                x86_512::pack_flat_codes_avx512(d, ranks, base_rank, out_ptr)
            }
            Kind::Avx2 | Kind::Avx512 | Kind::Avx512Ice if len >= 32 && d <= 7 => {
                x86::pack_flat_codes_avx2(d, ranks, base_rank, out_ptr, cap)
            }
            Kind::Scalar | Kind::Avx2 | Kind::Avx512 | Kind::Avx512Ice => 0,
        }
    }
}

pub(super) fn pack_bytes01_words(
    lvl: Level,
    chunks: &[[u8; 64]],
    xor: u64,
    dst: &mut [[MaybeUninit<u8>; 8]],
) {
    match lvl.get() {
        Kind::Avx2 | Kind::Avx512 | Kind::Avx512Ice => {
            // SAFETY: see the module docs.
            unsafe { x86::pack_bytes01_words_avx2(chunks, xor, dst) }
        }
        Kind::Scalar => {
            super::pack_bytes01_words_with(chunks, xor, dst, |c| super::pack_64_bytes01_scalar(c));
        }
    }
}

/// `bm` holds `ceil(ranks.len() / 8)` bytes.
pub(super) fn partition_ranks<const KL: bool, const KR: bool>(
    lvl: Level,
    ranks: &[u8],
    pivot: u8,
    bm: &mut [u8],
    left: &mut [u8],
    right: &mut [u8],
) -> usize {
    let len = ranks.len();
    let slack = |n: usize| (!KL || left.len() >= len + n) && (!KR || right.len() >= len + n);
    let (slack_512, slack_avx2) = (slack(super::PARTITION_SLACK), slack(8));
    // SAFETY: see the module docs; each kept output holds the kernel's trailing slack.
    unsafe {
        match lvl.get() {
            Kind::Avx512 | Kind::Avx512Ice if len >= 64 && slack_512 => {
                x86_512::partition_ranks_sides_avx512::<KL, KR>(ranks, pivot, bm, left, right)
            }
            Kind::Avx2 | Kind::Avx512 | Kind::Avx512Ice if len >= 16 && slack_avx2 => {
                x86::partition_ranks_sides_avx2::<KL, KR>(ranks, pivot, bm, left, right)
            }
            Kind::Scalar | Kind::Avx2 | Kind::Avx512 | Kind::Avx512Ice => {
                super::partition_ranks_sides_scalar::<KL, KR>(ranks, pivot, bm, left, right)
            }
        }
    }
}

pub(super) fn mapped_partition_available(lvl: Level) -> bool {
    match lvl.get() {
        Kind::Avx2 | Kind::Avx512 | Kind::Avx512Ice => true,
        Kind::Scalar => false,
    }
}

/// `bm` holds `ceil(symbols.len() / 8)` bytes, `left` and `right` 64 bytes more than
/// `symbols`, and every symbol is `<= max_sym`.
#[expect(clippy::too_many_arguments)]
pub(super) fn partition_mapped_root<const KL: bool, const KR: bool>(
    lvl: Level,
    symbols: &[u8],
    lut: &[u8; 256],
    max_sym: u8,
    pivot: u8,
    bm: &mut [u8],
    left: &mut [u8],
    right: &mut [u8],
) -> usize {
    let (s, p) = (symbols, pivot);
    // SAFETY: see the module docs, plus the bounds and symbol contract above. The table count
    // covers every symbol up to `max_sym`.
    unsafe {
        match lvl.get() {
            Kind::Avx512 | Kind::Avx512Ice if max_sym < 64 => {
                x86_512::mapped_partition::<1, KL, KR>(s, lut, p, bm, left, right)
            }
            Kind::Avx512 | Kind::Avx512Ice if max_sym < 128 => {
                x86_512::mapped_partition::<2, KL, KR>(s, lut, p, bm, left, right)
            }
            Kind::Avx512 | Kind::Avx512Ice => {
                x86_512::mapped_partition::<4, KL, KR>(s, lut, p, bm, left, right)
            }
            Kind::Avx2 if max_sym < 16 => {
                x86::partition_mapped_avx2::<1, KL, KR>(s, lut, p, bm, left, right)
            }
            Kind::Avx2 if max_sym < 32 => {
                x86::partition_mapped_avx2::<2, KL, KR>(s, lut, p, bm, left, right)
            }
            Kind::Avx2 if max_sym < 64 => {
                x86::partition_mapped_avx2::<4, KL, KR>(s, lut, p, bm, left, right)
            }
            Kind::Avx2 if max_sym < 128 => {
                x86::partition_mapped_avx2::<8, KL, KR>(s, lut, p, bm, left, right)
            }
            Kind::Avx2 => x86::partition_mapped_avx2::<16, KL, KR>(s, lut, p, bm, left, right),
            Kind::Scalar => unreachable!("checked by mapped_partition_available"),
        }
    }
}

/// Eight stripes: x86 cores have the shift throughput for the 8-way word split.
pub(super) const HISTOGRAM_FOUR_STRIPES: bool = false;

/// Scalar code has no calibration of its own; it shares the `AVX2` model.
pub(super) fn cost_target(lvl: Level) -> crate::cost::Target {
    match lvl.get() {
        Kind::Avx512 | Kind::Avx512Ice => crate::cost::Target::Avx512,
        Kind::Scalar | Kind::Avx2 => crate::cost::Target::Avx2,
    }
}

/// Shortest input for which the Ice Lake histogram beats scalar counting, including its scratch
/// allocation.
pub(super) const HIST_SIMD_MIN_BYTES: usize = 16 * 1024;

pub(super) fn accumulate_histogram_simd(lvl: Level, bytes: &[u8], counts: &mut [u64; 256]) -> bool {
    // SAFETY: see the module docs.
    unsafe {
        match lvl.get() {
            Kind::Avx512Ice => accumulate_at_avx2(bytes, counts) || histogram_at_ice(bytes, counts),
            Kind::Avx2 | Kind::Avx512 => accumulate_at_avx2(bytes, counts),
            Kind::Scalar => false,
        }
    }
}

/// # Safety
/// The CPU supports the [`Kind::Avx2`] set.
unsafe fn accumulate_at_avx2(bytes: &[u8], counts: &mut [u64; 256]) -> bool {
    // SAFETY: the caller's contract. Each kernel checks the whole input and commits saturating
    // counts only when it applies, leaving `counts` unchanged otherwise.
    bytes.len() >= 1024
        && unsafe {
            (bytes[0] <= 1 && x86::accumulate_boolean(bytes, counts))
                || x86::accumulate_dominant(bytes, counts)
        }
}

/// # Safety
/// The CPU supports the [`Kind::Avx512Ice`] set.
unsafe fn histogram_at_ice(bytes: &[u8], counts: &mut [u64; 256]) -> bool {
    // The vector fold uses ordinary additions. Preserve the public accumulator's saturating
    // semantics by using its scalar path when any bin could overflow.
    if bytes.len() < HIST_SIMD_MIN_BYTES
        || counts
            .iter()
            .any(|&count| count > u64::MAX - bytes.len() as u64)
    {
        return false;
    }
    // SAFETY: the caller's contract, and every count has room for `bytes.len()` additions.
    unsafe { x86_512::histogram_tail_ice(bytes, counts) };
    true
}

/// Struct-of-arrays encode tables for the AVX2 and AVX-512 gathers.
pub(crate) struct RansEncTables {
    pub(crate) x_max: [u32; 256],
    pub(crate) freq: [u32; 256],
    pub(crate) cumfreq: [u32; 256],
    /// Packed x86 encode slot: `mul32 | ((freq | (cumfreq << 12) | (shift << 23)) << 32)`.
    pub(crate) avx2_pack: [u64; 256],
}

impl RansEncTables {
    pub(crate) fn new(x_max: &[u32; 256], freq: &[u32; 256], cumfreq: &[u32; 256]) -> Box<Self> {
        let mut t = Box::new(Self {
            x_max: *x_max,
            freq: *freq,
            cumfreq: *cumfreq,
            avx2_pack: [0; 256],
        });
        for (i, pack) in t.avx2_pack.iter_mut().enumerate() {
            let (mul32, shift) = super::tables::recip32(freq[i]);
            debug_assert!(freq[i] <= 2048 && cumfreq[i] < 2048 && (31..=42).contains(&shift));
            let meta = freq[i] | (cumfreq[i] << 12) | (shift << 23);
            *pack = u64::from(mul32) | (u64::from(meta) << 32);
        }
        t
    }
}

pub(super) fn encode_byte_rans(
    lvl: Level,
    bm: &[u8],
    flip: u8,
    tail_mask: u8,
    tables: &RansEncTables,
    states: &mut [u32; 32],
    emitted_rev: &mut Vec<u16>,
) -> bool {
    use super::tables::run_rans_encode as run;
    // SAFETY: see the module docs; each kernel stores one word per lane per stripe plus at most a
    // 16-word overhang, the room `run_rans_encode` reserves.
    unsafe {
        match lvl.get() {
            Kind::Avx512 | Kind::Avx512Ice => run(bm.len(), emitted_rev, |out| {
                x86_512::encode_byte_rans_avx512(bm, flip, tail_mask, tables, states, out)
            }),
            Kind::Avx2 => run(bm.len(), emitted_rev, |out| {
                x86::encode_byte_rans_avx2(bm, flip, tail_mask, tables, states, out)
            }),
            Kind::Scalar => false,
        }
    }
}

pub(super) fn decode_byte_rans(
    lvl: Level,
    states: &mut [u32; 32],
    table: &[u32; 2048],
    words: &[[u8; 2]],
    xor_mask: u8,
    rans_l: u32,
    out: &mut [MaybeUninit<u8>],
) -> Option<crate::error::Result<usize>> {
    let (dst, len) = (out.as_mut_ptr().cast(), out.len());
    // SAFETY: see the module docs; `dst` holds `len` bytes.
    unsafe {
        match lvl.get() {
            Kind::Avx512 | Kind::Avx512Ice => Some(super::tables::rans_words_read(
                x86_512::decode_byte_rans_avx512(states, table, words, xor_mask, rans_l, dst, len),
            )),
            Kind::Avx2 => Some(super::tables::rans_words_read(x86::decode_byte_rans_avx2(
                states, table, words, xor_mask, rans_l, dst, len,
            ))),
            Kind::Scalar => None,
        }
    }
}

/// Copies the selected bytes of whole groups of `src` to `out`. Returns the bytes of `src` read,
/// a multiple of 8, and the bytes written.
///
/// # Safety
/// `mask` covers `src`, and `out` holds `COMPRESS_SLACK` bytes more than it selects.
pub(super) unsafe fn compress_masked(
    lvl: Level,
    mask: &[u8],
    src: &[u8],
    out: &mut [u8],
) -> (usize, usize) {
    // SAFETY: see the module docs, plus the caller's contract.
    unsafe {
        match lvl.get() {
            Kind::Avx512 | Kind::Avx512Ice => x86_512::compress_masked_avx512(mask, src, out),
            Kind::Avx2 => x86::compress_masked_avx2(mask, src, out),
            Kind::Scalar => (0, 0),
        }
    }
}

/// Checks `mask` against `lits` and `out` while expanding all of `out` in one kernel. Returns
/// whether they match, or `None` if this level has no such kernel.
pub(super) fn expand_checked(
    lvl: Level,
    mask: &[u8],
    lits: &[u8],
    unmasked: Unmasked,
    out: &mut [MaybeUninit<u8>],
) -> Option<bool> {
    // SAFETY: see the module docs.
    unsafe {
        match (lvl.get(), unmasked) {
            (Kind::Avx512 | Kind::Avx512Ice, Unmasked::Fill(fill)) => {
                Some(x86_512::expand_filled_avx512(mask, lits, fill, out))
            }
            (Kind::Avx512Ice, Unmasked::Repeat) => {
                Some(x86_512::expand_repeated_ice(mask, lits, out))
            }
            (Kind::Scalar | Kind::Avx2 | Kind::Avx512, _) => None,
        }
    }
}

/// Whether [`expand_words`] has a kernel at this level.
pub(super) fn expands_words(lvl: Level) -> bool {
    match lvl.get() {
        Kind::Avx2 | Kind::Avx512 | Kind::Avx512Ice => true,
        Kind::Scalar => false,
    }
}

/// Expands 64-byte words from `lits[used..]` while 64 literals are left. Returns the words written
/// and the literals read. A repeat needs `used > 0`.
pub(super) fn expand_words(
    lvl: Level,
    mask: &[[u8; 8]],
    lits: &[u8],
    used: usize,
    unmasked: Unmasked,
    out: &mut [[MaybeUninit<u8>; 64]],
) -> (usize, usize) {
    match lvl.get() {
        // SAFETY: see the module docs.
        Kind::Avx2 | Kind::Avx512 | Kind::Avx512Ice => unsafe {
            match unmasked {
                Unmasked::Fill(fill) => {
                    x86::expand_words_avx2::<false>(mask, lits, used, fill, out)
                }
                Unmasked::Repeat => x86::expand_words_avx2::<true>(mask, lits, used, 0, out),
            }
        },
        Kind::Scalar => (0, 0),
    }
}

/// # Safety
/// `dst_bytes` must be valid for `words_rev.len() * 2` byte writes.
pub(super) unsafe fn reverse_copy_u16_le(lvl: Level, words_rev: &[u16], dst_bytes: *mut u8) {
    let len = words_rev.len();
    // SAFETY: see the module docs, plus the caller's contract.
    unsafe {
        match lvl.get() {
            Kind::Avx512 | Kind::Avx512Ice if len >= 32 => {
                x86_512::reverse_copy_u16_le_avx512(words_rev, dst_bytes);
            }
            Kind::Avx2 | Kind::Avx512 | Kind::Avx512Ice if len >= 16 => {
                x86::reverse_copy_u16_le_avx2(words_rev, dst_bytes);
            }
            Kind::Scalar | Kind::Avx2 | Kind::Avx512 | Kind::Avx512Ice => {
                super::reverse_copy_u16_le_scalar(words_rev, dst_bytes);
            }
        }
    }
}

pub(super) fn count_pop01238_bytes(lvl: Level, bytes: &[u8], flip: u8) -> [usize; 5] {
    // SAFETY: see the module docs.
    unsafe {
        match lvl.get() {
            Kind::Avx512Ice => x86_512::count_pop01238_bytes_ice(bytes, flip),
            Kind::Avx2 | Kind::Avx512 if bytes.len() >= 32 => {
                x86::count_pop01238_bytes_avx2(bytes, flip)
            }
            Kind::Scalar | Kind::Avx2 | Kind::Avx512 => {
                super::count_pop01238_bytes_scalar(bytes, flip)
            }
        }
    }
}

/// The doubling kernels read triangular cost rows.
pub(super) const DP_TRIANGULAR_ROWS: bool = true;

pub(super) fn packed_dp_available(lvl: Level) -> bool {
    match lvl.get() {
        Kind::Avx2 => true,
        // AVX-512 sweeps rows with its own kernel.
        Kind::Scalar | Kind::Avx512 | Kind::Avx512Ice => false,
    }
}

/// Fixed model inputs shared by every packed DP row at a level. Only [`PackedDpSweep::new`] at
/// [`Kind::Avx2`] makes one, so holding one proves AVX2.
pub(crate) struct PackedDpSweep<'a> {
    model: x86_dp::PackedDpModel<'a>,
}

impl<'a> PackedDpSweep<'a> {
    pub(crate) fn new(
        lvl: Level,
        border: &'a [usize],
        bmax: usize,
        a_row: &'a [f32; 9],
        tc1: f32,
        dpt: [&'a [f32]; 2],
        stride: usize,
    ) -> Option<Self> {
        assert!(bmax <= 8 && border.iter().all(|&b| (1..=8).contains(&b)));
        assert!(
            (bmax + 1)
                .checked_mul(stride)
                .is_some_and(|need| dpt.iter().all(|p| p.len() >= need))
        );
        match lvl.get() {
            Kind::Avx2 => Some(Self {
                model: x86_dp::PackedDpModel {
                    border,
                    bmax,
                    a_row,
                    tc1,
                    dpt,
                    stride,
                },
            }),
            Kind::Scalar | Kind::Avx512 | Kind::Avx512Ice => None,
        }
    }

    #[inline]
    pub(crate) fn apply(
        &self,
        parity: usize,
        row: &mut [f32],
        marks: &mut [MaybeUninit<u8>],
        jcap: usize,
    ) {
        assert!(parity < 2 && row.len() > jcap && self.model.stride > jcap);
        assert!(marks.len() >= 8 * (jcap + 1).div_ceil(8));
        debug_assert!(row[..=jcap].iter().all(|&x| x >= 0.0));
        // SAFETY: construction proved AVX2 and checked the model bounds once. The row, mark-plane
        // and parity bounds are checked above for this call.
        unsafe {
            x86_dp::sweep_packed_avx2(
                &self.model,
                parity,
                row.as_mut_ptr(),
                marks.as_mut_ptr().cast(),
                jcap,
            );
        }
    }
}

/// `simd::dp_sweep_row_simd` checked the slice bounds.
#[expect(clippy::too_many_arguments)]
pub(super) fn dp_sweep_row(
    lvl: Level,
    row: &mut [f32],
    prow: &mut [MaybeUninit<u16>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    a_coeff: &[f32],
    tc1: f32,
    dpt: &[f32],
    stride: usize,
) -> bool {
    // SAFETY: see the module docs.
    unsafe {
        match lvl.get() {
            Kind::Avx512 | Kind::Avx512Ice => x86_512::dp_sweep_row_avx512(
                row, prow, jcap, border, bmax, a_coeff, tc1, dpt, stride,
            ),
            Kind::Avx2 => {
                x86::dp_sweep_row_avx2(row, prow, jcap, border, bmax, a_coeff, tc1, dpt, stride);
            }
            Kind::Scalar => return false,
        }
    }
    true
}

/// # Safety
/// The contract of `simd::dp_double_row_simd`, which checked the slice bounds.
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn dp_double_row<const TRI: bool>(
    lvl: Level,
    cost: &mut [MaybeUninit<f32>],
    w: usize,
    nrow_off: usize,
    jlo: usize,
    jhi2: usize,
    t0: usize,
    pp: usize,
    a0: f32,
    tcz: f32,
    dp0: &[f32],
) -> bool {
    // The kernels index `cost` with `i32` lanes.
    let fits = cost.len() < i32::MAX as usize;
    // SAFETY: see the module docs, plus the caller's contract.
    unsafe {
        match lvl.get() {
            Kind::Avx512 | Kind::Avx512Ice if fits => {
                let w = if TRI { 0 } else { w };
                x86_512::dp_double_row_avx512::<TRI>(
                    cost, w, nrow_off, jlo, jhi2, t0, pp, a0, tcz, dp0,
                );
            }
            Kind::Avx2 if fits && TRI => {
                x86::dp_double_row_triangular_avx2(cost, nrow_off, jlo, jhi2, t0, pp, a0, tcz, dp0);
            }
            Kind::Avx2 if fits => {
                x86::dp_double_row_avx2(cost, w, nrow_off, jlo, jhi2, t0, pp, a0, tcz, dp0);
            }
            Kind::Scalar | Kind::Avx2 | Kind::Avx512 | Kind::Avx512Ice => return false,
        }
    }
    true
}

/// Per-thread level caps for tests and the offline oracle: [`level`] never returns more than the
/// cap.
#[cfg(all(any(test, feature = "oracle"), feature = "std"))]
pub(crate) mod level_caps {
    use alloc::vec::Vec;
    use core::cell::Cell;

    use super::Kind;
    use super::Level;

    std::thread_local! {
        static CAP: Cell<Kind> = const { Cell::new(Kind::Avx512Ice) };
    }

    /// The lower of the detected level and the cap.
    pub(super) fn cap(detected: Kind) -> Kind {
        let cap = CAP.with(Cell::get);
        if (cap as u8) < (detected as u8) {
            cap
        } else {
            detected
        }
    }

    /// Every level this CPU runs, highest first, whatever the cap.
    pub(crate) fn levels() -> Vec<Level> {
        let top = super::detected();
        [Kind::Avx512Ice, Kind::Avx512, Kind::Avx2, Kind::Scalar]
            .into_iter()
            .filter(|&k| (k as u8) <= (top.kind as u8))
            .map(|kind| Level { kind, ..top })
            .collect()
    }

    /// The unrestricted cap may exceed hardware support. Never expose it as a `Level`.
    pub(in crate::simd) fn set_cap(lvl: Level) {
        CAP.set(lvl.kind);
    }

    /// Whether a fused root merge ran since the last call.
    #[cfg(test)]
    pub(crate) fn take_used_fusion() -> bool {
        super::x86_512::fused::USED_FUSION.take()
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "std")]
    /// Cross-check the levels exercised by tests against an independent detector.
    /// Otherwise a regression in detection can silently skip every vector test.
    #[test]
    fn levels_match_host_features() {
        use super::{Kind, Level, level_caps};
        use std::is_x86_feature_detected as has;

        let avx2 = has!("avx2") && has!("popcnt");
        let avx512 = avx2
            && has!("avx512f")
            && has!("avx512bw")
            && has!("avx512vl")
            && has!("avx512vbmi")
            && has!("avx512vbmi2")
            && has!("avx512dq")
            && has!("bmi2");
        let ice = avx512 && has!("avx512vpopcntdq") && has!("gfni") && has!("avx512bitalg");
        let mut levels = level_caps::levels().into_iter().rev().map(Level::get);
        assert_eq!(levels.next(), Some(Kind::Scalar));
        if avx2 {
            assert_eq!(levels.next(), Some(Kind::Avx2));
        }
        if avx512 {
            assert_eq!(levels.next(), Some(Kind::Avx512));
        }
        if ice {
            assert_eq!(levels.next(), Some(Kind::Avx512Ice));
        }
        assert_eq!(levels.next(), None);
    }
}
