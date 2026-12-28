// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! The kernel each `aarch64` NEON level runs, for every op that takes a [`Level`].
//!
//! Each function here is called only from its op in `simd/mod.rs`, which checks the bounds the
//! kernels rely on. Each `unsafe` block calls kernels that need only NEON, which the target
//! enables at compile time.
//!
//! The kernels: 64B/iter `vcntq` popcount, 1-iter software-pipelined `SABD` two-table `vqtbl2q`
//! merges, 64B/iter table-free `vqtbl1q` `merge_cst_cst`, `d in 2..=8` flat pack and unpack
//! (including 16-wide `ryg` `d = 7`), 1- to 3-table shuffles and a 16-register gather for LUT maps,
//! node-specialized encoder partitions (`build_bitmap_ge_neon`, `partition_one_side_neon`,
//! `p16rev` `partition_ranks_neon`), 32-lane byte-rANS encode/decode, and 8-stripe histogram.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use super::Unmasked;
use super::neon;

/// The kernel set a call may use. Only [`level`] makes one, so holding one proves the CPU
/// supports it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Level(Kind);

/// The kernel set this build runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// Portable code only. Tests that disable NEON run at this level.
    #[cfg_attr(
        not(all(any(test, feature = "oracle"), feature = "std")),
        expect(dead_code, reason = "only level caps reach the scalar level")
    )]
    Scalar,
    /// `aarch64` NEON, known at compile time.
    Neon,
}

impl Level {
    /// The level to `match` on. Without level caps this is always [`Kind::Neon`], so every `match`
    /// folds to its NEON arm.
    #[inline]
    fn get(self) -> Kind {
        if cfg!(all(any(test, feature = "oracle"), feature = "std")) {
            self.0
        } else {
            Kind::Neon
        }
    }
}

/// Returns [`Kind::Neon`], unless a test capped the level.
#[inline]
pub(crate) fn level() -> Level {
    #[cfg(all(any(test, feature = "oracle"), feature = "std"))]
    if level_caps::scalar_only() {
        return Level(Kind::Scalar);
    }
    Level(Kind::Neon)
}

pub(super) fn popcount_bits(lvl: Level, bm: &[u8], bit_len: usize) -> usize {
    match lvl.get() {
        // The kernel's `u16` lane counters cover at most 524,280 bits.
        // SAFETY: see the module docs.
        Kind::Neon if (128..=524_280).contains(&bit_len) => unsafe {
            neon::popcount_bits_neon(bm, bit_len)
        },
        Kind::Scalar | Kind::Neon => super::popcount_bits_scalar(bm, bit_len),
    }
}

pub(super) fn rank_before(lvl: Level, bm: &[u8], pos: usize) -> usize {
    match lvl.get() {
        // Mask the vector holding `pos` rather than count up to 15 trailing bytes one by one.
        // SAFETY: see the module docs, and the guard covers the kernel's bounds.
        Kind::Neon if pos < 524_288 && pos / 128 < bm.len() / 16 => unsafe {
            neon::rank_before_neon(bm, pos)
        },
        // SAFETY: see the module docs.
        Kind::Neon if (128..=524_280).contains(&pos) => unsafe {
            neon::popcount_bits_neon(bm, pos)
        },
        Kind::Scalar | Kind::Neon => super::popcount_bits_scalar(bm, pos),
    }
}

pub(super) fn all_bytes_eq(lvl: Level, bytes: &[u8], expected: u8) -> bool {
    match lvl.get() {
        Kind::Neon => all_bytes_eq_at_neon(bytes, expected),
        Kind::Scalar => super::all_bytes_eq_scalar(bytes, expected),
    }
}

pub(super) fn pack_eq_bytes(lvl: Level, src: &[u8], target_sym: u8, bm: &mut [u8]) -> usize {
    match lvl.get() {
        // SAFETY: see the module docs.
        Kind::Neon if src.len() >= 8 => unsafe { neon::pack_eq_bytes_neon(src, target_sym, bm) },
        Kind::Scalar | Kind::Neon => super::pack_eq_bytes_scalar(src, target_sym, bm),
    }
}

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

pub(super) fn fused_root_available(lvl: Level) -> bool {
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
        Kind::Scalar | Kind::Neon => unreachable!("checked by fused_root_available"),
    }
}

pub(super) fn merge_stacked(
    lvl: Level,
    _root: &[u8],
    _child: &[u8],
    _streams: &[u8],
    _right_len: usize,
    _last_len: usize,
    _out: &mut [u8],
) -> Result<(), (usize, usize)> {
    match lvl.get() {
        Kind::Scalar | Kind::Neon => unreachable!("checked by fused_root_available"),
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
    // SAFETY: see the module docs, plus the caller's contract.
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

#[inline]
pub(super) fn merge_cst_cst(lvl: Level, bm: &[u8], k: usize, cst0: u8, cst1: u8, out: &mut [u8]) {
    match lvl.get() {
        // SAFETY: see the module docs. `out.len() == k`.
        Kind::Neon => unsafe { neon::merge_cst_cst_neon(bm, k, cst0, cst1, out) },
        Kind::Scalar => super::merge_cst_cst_scalar(bm, k, cst0, cst1, out),
    }
}

pub(super) fn unpack_vertical_tiles(
    lvl: Level,
    depth: u8,
    src: &[u8],
    lut: &[u8; 256],
    out: &mut [u8],
) {
    match lvl.get() {
        Kind::Neon => match depth {
            2 => neon::unpack_vertical::<2>(src, lut, out),
            3 => neon::unpack_vertical::<3>(src, lut, out),
            4 => neon::unpack_vertical::<4>(src, lut, out),
            5 => neon::unpack_vertical::<5>(src, lut, out),
            6 => neon::unpack_vertical::<6>(src, lut, out),
            7 => neon::unpack_vertical::<7>(src, lut, out),
            _ => unreachable!("invalid vertical flat depth {depth}"),
        },
        Kind::Scalar => super::unpack_vertical_tiles_scalar(depth, src, lut, out),
    }
}

#[inline]
pub(super) fn unpack_flat_codes(
    lvl: Level,
    d: u8,
    n: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    out: &mut [u8],
) {
    let c2s_64 = &c2s.as_chunks::<64>().0[0];
    // SAFETY: see the module docs. `d in 2..=7`, `out.len() == n` and `packed`
    // covers `n` codes.
    unsafe {
        match lvl.get() {
            Kind::Neon => match d {
                2 if n >= 16 => neon::unpack_flat_d2_neon(n, packed, c2s_64, out),
                3 if n >= 8 => neon::unpack_flat_d3_neon(n, packed, c2s_64, out),
                4 if n >= 16 => neon::unpack_flat_d4_neon(n, packed, c2s_64, out),
                5 if n >= 8 => neon::unpack_flat_d5_neon(n, packed, c2s_64, out),
                6 if n >= 8 => neon::unpack_flat_d6_neon(n, packed, c2s_64, out),
                7 if n >= 16 => neon::unpack_flat_d7_neon(n, packed, c2s, out),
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
    // SAFETY: see the module docs; `dst` holds `src.len()` bytes, plus the contract
    // above; the bounded kernel needs `max_sym < 192`.
    unsafe {
        match lvl.get() {
            Kind::Neon if src.len() >= 16 && max_sym < 192 => {
                neon::map_bytes_lut_bounded_neon::<CHECK_FF>(src, lut, max_sym, dst.as_mut_ptr())
            }
            Kind::Neon if src.len() >= 16 => {
                neon::map_bytes_lut_neon::<CHECK_FF>(src, lut, dst.as_mut_ptr())
            }
            Kind::Scalar | Kind::Neon => super::map_bytes_lut_scalar::<CHECK_FF>(src, lut, dst),
        }
    }
}

fn find_first_unseen_at_neon(bytes: &[u8], seen_bits: &[u8; 32]) -> Option<usize> {
    if bytes.len() >= 64 {
        // SAFETY: see the module docs.
        unsafe { neon::find_first_unseen_neon(bytes, seen_bits) }
    } else {
        super::find_first_unseen_scalar(bytes, seen_bits)
    }
}

fn all_bytes_eq_at_neon(bytes: &[u8], expected: u8) -> bool {
    if bytes.len() >= 16 {
        // SAFETY: see the module docs.
        unsafe { neon::all_bytes_eq_neon(bytes, expected) }
    } else {
        super::all_bytes_eq_scalar(bytes, expected)
    }
}

pub(super) fn patch_unseen_counts(lvl: Level, bytes: &[u8], counts: &mut [u64; 256]) {
    use super::patch_unseen_counts_with as with;
    match lvl.get() {
        Kind::Neon => with(
            bytes,
            counts,
            all_bytes_eq_at_neon,
            find_first_unseen_at_neon,
        ),
        Kind::Scalar => with(
            bytes,
            counts,
            super::all_bytes_eq_scalar,
            super::find_first_unseen_scalar,
        ),
    }
}

pub(super) fn all_bytes_covered(lvl: Level, bytes: &[u8], lens: &[u8; 256]) -> bool {
    use super::all_bytes_covered_with as with;
    match lvl.get() {
        Kind::Neon => with(bytes, lens, all_bytes_eq_at_neon, find_first_unseen_at_neon),
        Kind::Scalar => with(
            bytes,
            lens,
            super::all_bytes_eq_scalar,
            super::find_first_unseen_scalar,
        ),
    }
}

pub(super) fn try_encode_flat_root(
    lvl: Level,
    d: u8,
    symbols: &[u8],
    sym_to_rank: &[u8; 256],
    has_all_256: bool,
    dst: &mut Vec<u8>,
) -> Option<bool> {
    match lvl.get() {
        // SAFETY: see the module docs; the kernel stores only inside `cap` bytes,
        // initializes `done * d / 8` bytes and returns a multiple of 8.
        Kind::Neon if symbols.len() >= 32 => Some(unsafe {
            encode_flat_root_with(d, symbols, sym_to_rank, has_all_256, dst, |out, cap| {
                if has_all_256 {
                    neon::encode_flat_root_neon::<false>(d, symbols, sym_to_rank, out, cap)
                } else {
                    neon::encode_flat_root_neon::<true>(d, symbols, sym_to_rank, out, cap)
                }
            })
        }),
        Kind::Scalar | Kind::Neon => None,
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
    match lvl.get() {
        // SAFETY: see the module docs, plus the caller's contract.
        Kind::Neon if ranks.len() >= 16 => unsafe {
            neon::pack_flat_codes_neon(d, ranks, base_rank, out_ptr, cap)
        },
        Kind::Scalar | Kind::Neon => 0,
    }
}

pub(super) fn pack_bytes01_words(
    lvl: Level,
    chunks: &[[u8; 64]],
    xor: u64,
    dst: &mut [[MaybeUninit<u8>; 8]],
) {
    match lvl.get() {
        Kind::Neon => super::pack_bytes01_words_with(chunks, xor, dst, |c| {
            // SAFETY: see the module docs.
            unsafe { neon::pack_64_bytes01_neon(c) }
        }),
        Kind::Scalar => {
            super::pack_bytes01_words_with(chunks, xor, dst, |c| super::pack_64_bytes01_scalar(c));
        }
    }
}

/// `simd::try_encode_flat_root` around an arch's fused kernel, which gets the output pointer and the
/// number of writable bytes behind it and returns `Ok(done)`, or `Err(())` on a missing symbol.
///
/// # Safety
/// `kernel` writes only inside its capacity, initializes the first `done * d / 8` bytes, and
/// returns a `done <= symbols.len()` that is a multiple of 8.
#[inline]
unsafe fn encode_flat_root_with(
    d: u8,
    symbols: &[u8],
    sym_to_rank: &[u8; 256],
    has_all_256: bool,
    dst: &mut Vec<u8>,
    kernel: impl FnOnce(*mut u8, usize) -> Result<usize, ()>,
) -> bool {
    let len = symbols.len();
    let start_len = dst.len();
    let nbytes = (len * usize::from(d)).div_ceil(8);
    // Reserve 16 bytes past `nbytes` so 16-byte SIMD stores never touch unreserved memory.
    dst.reserve(nbytes + 16);
    // SAFETY: `dst` has at least `nbytes + 16` spare bytes after `start_len`.
    let Ok(done) = kernel(unsafe { dst.as_mut_ptr().add(start_len) }, nbytes + 16) else {
        return true;
    };
    if done < len {
        if !has_all_256
            && symbols[done..]
                .iter()
                .any(|&s| sym_to_rank[usize::from(s)] == 0xFF)
        {
            return true;
        }
        // SAFETY: `done` is a multiple of 8 (`done * d` is byte-aligned) and
        // `dst[start_len..start_len + nbytes]` covers the remaining packed bytes.
        unsafe {
            super::pack_flat_tail_raw(
                d,
                symbols,
                done,
                |sym| sym_to_rank[usize::from(sym)],
                dst.as_mut_ptr().add(start_len),
            );
        }
    }
    // SAFETY: the kernel and the tail initialized every byte in `start_len..start_len + nbytes`.
    unsafe { dst.set_len(start_len + nbytes) };
    false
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
    let both = len >= 16 && left.len() >= len + 8 && right.len() >= len + 8;
    let slack = super::PARTITION_SLACK;
    let (left_fits, right_fits) = (left.len() >= len + slack, right.len() >= len + slack);
    // SAFETY: see the module docs; each kept output holds the kernel's trailing
    // slack, and `len <= 524_280` keeps the bitmap kernel's `u16` lanes from wrapping.
    unsafe {
        match lvl.get() {
            Kind::Neon if KL && KR && both => {
                neon::partition_ranks_neon(ranks, pivot, bm, left, right)
            }
            Kind::Neon if KL && !KR && left_fits => {
                neon::partition_one_side_neon::<false>(ranks, pivot, bm, left)
            }
            Kind::Neon if !KL && KR && right_fits => {
                neon::partition_one_side_neon::<true>(ranks, pivot, bm, right)
            }
            Kind::Neon if !KL && !KR && len <= 524_280 => {
                neon::build_bitmap_ge_neon(ranks, pivot, bm)
            }
            Kind::Scalar | Kind::Neon => {
                super::partition_ranks_sides_scalar::<KL, KR>(ranks, pivot, bm, left, right)
            }
        }
    }
}

pub(super) fn mapped_partition_available(lvl: Level) -> bool {
    match lvl.get() {
        Kind::Scalar | Kind::Neon => false,
    }
}

#[expect(clippy::too_many_arguments)]
pub(super) fn partition_mapped_root<const KL: bool, const KR: bool>(
    lvl: Level,
    _symbols: &[u8],
    _lut: &[u8; 256],
    _max_sym: u8,
    _pivot: u8,
    _bm: &mut [u8],
    _left: &mut [u8],
    _right: &mut [u8],
) -> usize {
    match lvl.get() {
        Kind::Scalar | Kind::Neon => unreachable!("checked by mapped_partition_available"),
    }
}

/// Four stripes except on Apple cores: on Neoverse V1 / Graviton3 (64 KiB L1D, two shift pipes),
/// 4-stripe `ldrb` (4 KiB L1-resident, no `ubfx`) beats 8-stripe `u64` + `ubfx` by ~20–30% on
/// 128 KiB segments.
pub(super) const HISTOGRAM_FOUR_STRIPES: bool = cfg!(not(target_vendor = "apple"));

/// Scalar code has no calibration of its own; it shares the NEON model.
pub(super) fn cost_target(lvl: Level) -> crate::cost::Target {
    match lvl.get() {
        Kind::Scalar | Kind::Neon => crate::cost::Target::Neon,
    }
}

pub(super) fn accumulate_histogram_simd(lvl: Level, bytes: &[u8], counts: &mut [u64; 256]) -> bool {
    match lvl.get() {
        // SAFETY: see the module docs. The kernel validates the complete alphabet
        // before committing saturating counts.
        Kind::Neon if bytes.len() >= 1024 && bytes[0] <= 1 => unsafe {
            neon::accumulate_boolean(bytes, counts)
        },
        Kind::Scalar | Kind::Neon => false,
    }
}

/// One 16-byte encode slot, loaded whole by the NEON kernel.
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub(super) struct RansEncSlot16 {
    pub(super) x_max: u32,
    pub(super) mul32: u32,
    pub(super) neg_sh: i32,
    pub(super) freq_cum: u32,
}

/// 16-byte aligned encode slots for the NEON kernel.
pub(crate) struct RansEncTables {
    slots16: [RansEncSlot16; 256],
}

impl RansEncTables {
    pub(crate) fn new(x_max: &[u32; 256], freq: &[u32; 256], cumfreq: &[u32; 256]) -> Box<Self> {
        let mut t = Box::new(Self {
            slots16: [RansEncSlot16::default(); 256],
        });
        for (i, slot) in t.slots16.iter_mut().enumerate() {
            let (mul32, shift) = super::tables::recip32(freq[i]);
            *slot = RansEncSlot16 {
                x_max: x_max[i],
                mul32,
                neg_sh: -(shift as i32),
                freq_cum: freq[i] | (cumfreq[i] << 16),
            };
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
    match lvl.get() {
        // SAFETY: see the module docs, and the kernel stores inside the room
        // `run_rans_encode` reserves.
        Kind::Neon => unsafe {
            super::tables::run_rans_encode(bm.len(), emitted_rev, |out| {
                neon::encode_byte_rans_neon(bm, flip, tail_mask, &tables.slots16, states, out)
            })
        },
        Kind::Scalar => false,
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
    match lvl.get() {
        // SAFETY: see the module docs; `dst` holds `len` bytes.
        Kind::Neon => Some(super::tables::rans_words_read(unsafe {
            neon::decode_byte_rans_neon(states, table, words, xor_mask, rans_l, dst, len)
        })),
        Kind::Scalar => None,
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
    match lvl.get() {
        // SAFETY: see the module docs, plus the caller's contract.
        Kind::Neon => unsafe { neon::compress_masked_neon(mask, src, out) },
        Kind::Scalar => (0, 0),
    }
}

/// NEON expands by [`expand_words`] alone.
pub(super) const fn expand_checked(
    _: Level,
    _mask: &[u8],
    _lits: &[u8],
    _unmasked: Unmasked,
    _out: &mut [MaybeUninit<u8>],
) -> Option<bool> {
    None
}

/// Whether [`expand_words`] has a kernel at this level.
pub(super) fn expands_words(lvl: Level) -> bool {
    match lvl.get() {
        Kind::Neon => true,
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
        Kind::Neon => unsafe {
            match unmasked {
                Unmasked::Fill(fill) => {
                    neon::expand_words_neon::<false>(mask, lits, used, fill, out)
                }
                Unmasked::Repeat => neon::expand_words_neon::<true>(mask, lits, used, 0, out),
            }
        },
        Kind::Scalar => (0, 0),
    }
}

/// # Safety
/// `dst_bytes` must be valid for `words_rev.len() * 2` byte writes.
pub(super) unsafe fn reverse_copy_u16_le(lvl: Level, words_rev: &[u16], dst_bytes: *mut u8) {
    // SAFETY: see the module docs, plus the caller's contract.
    unsafe {
        match lvl.get() {
            Kind::Neon => neon::reverse_copy_u16_le_neon(words_rev, dst_bytes),
            Kind::Scalar => super::reverse_copy_u16_le_scalar(words_rev, dst_bytes),
        }
    }
}

pub(super) fn count_pop01238_bytes(lvl: Level, bytes: &[u8], flip: u8) -> [usize; 5] {
    match lvl.get() {
        // SAFETY: see the module docs.
        Kind::Neon if bytes.len() >= 16 => unsafe { neon::count_pop01238_bytes_neon(bytes, flip) },
        Kind::Scalar | Kind::Neon => super::count_pop01238_bytes_scalar(bytes, flip),
    }
}

/// The doubling kernel reads fixed-width cost rows.
pub(super) const DP_TRIANGULAR_ROWS: bool = false;

pub(super) fn packed_dp_available(lvl: Level) -> bool {
    match lvl.get() {
        Kind::Scalar | Kind::Neon => false,
    }
}

/// No packed sweep kernel here, so no value of this type exists.
pub(crate) struct PackedDpSweep<'a> {
    never: core::convert::Infallible,
    _model: core::marker::PhantomData<&'a ()>,
}

impl<'a> PackedDpSweep<'a> {
    pub(crate) fn new(
        _lvl: Level,
        _border: &'a [usize],
        _bmax: usize,
        _a_row: &'a [f32; 9],
        _tc1: f32,
        _dpt: [&'a [f32]; 2],
        _stride: usize,
    ) -> Option<Self> {
        None
    }

    pub(crate) fn apply(
        &self,
        _parity: usize,
        _row: &mut [f32],
        _marks: &mut [core::mem::MaybeUninit<u8>],
        _jcap: usize,
    ) {
        match self.never {}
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
    // The register-resident kernel covers `jcap < 36` when rows hold whole 20- or 36-lane groups.
    let need_len = if jcap < 20 { 20 } else { 36 };
    let resident = jcap < 36 && stride >= 36 && row.len() >= need_len && prow.len() >= need_len;
    // SAFETY: see the module docs.
    unsafe {
        match lvl.get() {
            Kind::Neon if resident => {
                neon::dp_sweep_row_neon(row, prow, jcap, border, bmax, a_coeff, tc1, dpt, stride);
            }
            Kind::Neon => neon::dp_sweep_row_neon_general(
                row, prow, jcap, border, bmax, a_coeff, tc1, dpt, stride,
            ),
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
    match lvl.get() {
        // SAFETY: see the module docs, plus the caller's contract.
        // No triangular kernel: `DP_TRIANGULAR_ROWS` is false here.
        Kind::Neon if !TRI => unsafe {
            neon::dp_double_row_neon(cost, w, nrow_off, jlo, jhi2, t0, pp, a0, tcz, dp0);
        },
        Kind::Scalar | Kind::Neon => return false,
    }
    true
}

/// Per-thread level caps for tests and the offline oracle.
#[cfg(all(any(test, feature = "oracle"), feature = "std"))]
pub(crate) mod level_caps {
    use alloc::vec;
    use alloc::vec::Vec;
    use core::cell::Cell;

    use super::Kind;
    use super::Level;

    std::thread_local! {
        static SCALAR_ONLY: Cell<bool> = const { Cell::new(false) };
    }

    pub(super) fn scalar_only() -> bool {
        SCALAR_ONLY.with(Cell::get)
    }

    /// Every level this CPU runs, highest first, whatever the cap.
    pub(crate) fn levels() -> Vec<Level> {
        vec![Level(Kind::Neon), Level(Kind::Scalar)]
    }

    pub(in crate::simd) fn set_cap(lvl: Level) {
        SCALAR_ONLY.set(lvl.0 == Kind::Scalar);
    }

    /// Whether a fused root merge ran since the last call: never, on this arch.
    #[cfg(test)]
    pub(crate) fn take_used_fusion() -> bool {
        false
    }
}
