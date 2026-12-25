// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Targets without SIMD kernels run the portable version of every op.

/// The only level on this target: portable code. Ops take it to share the SIMD arches' signatures.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Level(());

/// Returns the only [`Level`].
#[inline]
pub(crate) fn level() -> Level {
    Level(())
}

pub(super) fn popcount_bits(_: Level, bm: &[u8], bit_len: usize) -> usize {
    super::popcount_bits_scalar(bm, bit_len)
}

pub(super) fn rank_before(_: Level, bm: &[u8], pos: usize) -> usize {
    super::popcount_bits_scalar(bm, pos)
}

pub(super) fn all_bytes_eq(_: Level, bytes: &[u8], expected: u8) -> bool {
    super::all_bytes_eq_scalar(bytes, expected)
}

pub(super) fn pack_eq_bytes(_: Level, src: &[u8], target_sym: u8, bm: &mut [u8]) -> usize {
    super::pack_eq_bytes_scalar(src, target_sym, bm)
}

pub(super) fn encode_spine_available(_: Level) -> bool {
    false
}

pub(super) fn encode_spine_bits(
    _: Level,
    _src: &[u8],
    _leaves: [u8; 2],
    _root_right: bool,
    _out: &mut [u8],
    _stride: usize,
) -> Option<(usize, usize)> {
    None
}

pub(super) fn merges_need_overread(_: Level, _has_vec_vec: bool) -> bool {
    true
}

pub(super) fn fused_root_available(_: Level) -> bool {
    false
}

pub(super) fn merge_flat4(
    _: Level,
    _bitmap: &[u8],
    _packed: &[u8],
    _symbols: &[u8; 256],
    _right: &[u8],
    _out: &mut [u8],
) -> usize {
    unreachable!("checked by fused_root_available")
}

pub(super) fn merge_stacked(
    _: Level,
    _root: &[u8],
    _child: &[u8],
    _streams: &[u8],
    _right_len: usize,
    _last_len: usize,
    _out: &mut [u8],
) -> Result<(), (usize, usize)> {
    unreachable!("checked by fused_root_available")
}

/// # Safety
/// The bounds and aliasing contract of `simd::merge_vec_vec_raw`.
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn merge_vec_vec(
    _: Level,
    bm: &[u8],
    k: usize,
    l_base: *const u8,
    l_len: usize,
    r_base: *const u8,
    r_len: usize,
    out_ptr: *mut u8,
) -> usize {
    // SAFETY: the caller's contract.
    unsafe { super::merge_vec_vec_tail_raw(bm, 0, k, l_base, 0, l_len, r_base, 0, r_len, out_ptr) }
}

/// # Safety
/// The bounds and aliasing contract of `simd::merge_cst_side_raw`.
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn merge_cst_side<const INVERT: bool>(
    _: Level,
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    v_len: usize,
    _vector_count: usize,
    out_ptr: *mut u8,
) -> usize {
    // SAFETY: the caller's contract.
    unsafe {
        super::merge_cst_side_tail_raw::<INVERT>(bm, 0, k, cst_sym, v_base, 0, v_len, out_ptr)
    }
}

pub(super) fn merge_cst_cst(_: Level, bm: &[u8], k: usize, cst0: u8, cst1: u8, out: &mut [u8]) {
    super::merge_cst_cst_scalar(bm, k, cst0, cst1, out);
}

pub(super) fn unpack_vertical_tiles(
    _: Level,
    depth: u8,
    src: &[u8],
    lut: &[u8; 256],
    out: &mut [u8],
) {
    super::unpack_vertical_tiles_scalar(depth, src, lut, out);
}

pub(super) fn unpack_flat_codes(
    _: Level,
    d: u8,
    n: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    out: &mut [u8],
) {
    super::unpack_flat_scalar(d, n, packed, c2s, out);
}

pub(super) fn map_bytes_lut<const CHECK_FF: bool>(
    _: Level,
    src: &[u8],
    lut: &[u8; 256],
    _max_sym: u8,
    dst: &mut [u8],
) -> bool {
    super::map_bytes_lut_scalar::<CHECK_FF>(src, lut, dst)
}

pub(super) fn patch_unseen_counts(_: Level, bytes: &[u8], counts: &mut [u64; 256]) {
    super::patch_unseen_counts_with(
        bytes,
        counts,
        super::all_bytes_eq_scalar,
        super::find_first_unseen_scalar,
    );
}

pub(super) fn all_bytes_covered(_: Level, bytes: &[u8], lens: &[u8; 256]) -> bool {
    super::all_bytes_covered_with(
        bytes,
        lens,
        super::all_bytes_eq_scalar,
        super::find_first_unseen_scalar,
    )
}

pub(super) fn try_encode_flat_root(
    _: Level,
    _d: u8,
    _symbols: &[u8],
    _sym_to_rank: &[u8; 256],
    _has_all_256: bool,
    _dst: &mut alloc::vec::Vec<u8>,
) -> Option<bool> {
    None
}

/// # Safety
/// No kernel writes here; the signature matches the SIMD arches.
pub(super) unsafe fn pack_flat_codes_prefix(
    _: Level,
    _d: u8,
    _ranks: &[u8],
    _base_rank: u8,
    _out_ptr: *mut u8,
    _cap: usize,
) -> usize {
    0
}

pub(super) fn pack_bytes01_words(
    _: Level,
    chunks: &[[u8; 64]],
    xor: u64,
    dst: &mut [[core::mem::MaybeUninit<u8>; 8]],
) {
    super::pack_bytes01_words_with(chunks, xor, dst, |c| super::pack_64_bytes01_scalar(c));
}

pub(super) fn partition_ranks<const KL: bool, const KR: bool>(
    _: Level,
    ranks: &[u8],
    pivot: u8,
    bm: &mut [u8],
    left: &mut [u8],
    right: &mut [u8],
) -> usize {
    super::partition_ranks_sides_scalar::<KL, KR>(ranks, pivot, bm, left, right)
}

pub(super) fn mapped_partition_available(_: Level) -> bool {
    false
}

#[expect(clippy::too_many_arguments)]
pub(super) fn partition_mapped_root<const KL: bool, const KR: bool>(
    _: Level,
    _symbols: &[u8],
    _lut: &[u8; 256],
    _max_sym: u8,
    _pivot: u8,
    _bm: &mut [u8],
    _left: &mut [u8],
    _right: &mut [u8],
) -> usize {
    unreachable!("checked by mapped_partition_available")
}

/// Four stripes on non-Apple `aarch64` (see `arch_neon.rs`), eight elsewhere.
pub(super) const HISTOGRAM_FOUR_STRIPES: bool =
    cfg!(all(target_arch = "aarch64", not(target_vendor = "apple")));

/// Scalar code has no calibration of its own: `aarch64` shares the NEON model, every other target
/// the `AVX2` one.
pub(super) fn cost_target(_: Level) -> crate::cost::Target {
    if cfg!(target_arch = "aarch64") {
        crate::cost::Target::Neon
    } else {
        crate::cost::Target::Avx2
    }
}

pub(super) fn accumulate_histogram_simd(_: Level, _bytes: &[u8], _counts: &mut [u64; 256]) -> bool {
    false
}

/// No encode kernel reads tables here.
pub(crate) struct RansEncTables;

impl RansEncTables {
    #[expect(
        clippy::unnecessary_box_returns,
        reason = "same signature as the SIMD arches' large tables"
    )]
    pub(crate) fn new(
        _x_max: &[u32; 256],
        _freq: &[u32; 256],
        _cumfreq: &[u32; 256],
    ) -> alloc::boxed::Box<Self> {
        alloc::boxed::Box::new(Self)
    }
}

pub(super) fn encode_byte_rans(
    _: Level,
    _bm: &[u8],
    _flip: u8,
    _tail_mask: u8,
    _tables: &RansEncTables,
    _states: &mut [u32; 32],
    _emitted_rev: &mut alloc::vec::Vec<u16>,
) -> bool {
    false
}

pub(super) fn decode_byte_rans(
    _: Level,
    _states: &mut [u32; 32],
    _table: &[u32; 2048],
    _words: &[[u8; 2]],
    _xor_mask: u8,
    _rans_l: u32,
    _out: &mut [core::mem::MaybeUninit<u8>],
) -> Option<crate::error::Result<usize>> {
    None
}

/// Copies the selected bytes of whole groups of `src` to `out`. Returns the bytes of `src` read,
/// a multiple of 8, and the bytes written.
///
/// # Safety
/// `mask` covers `src`, and `out` holds `COMPRESS_SLACK` bytes more than it selects.
pub(super) const unsafe fn compress_masked(
    _: Level,
    _mask: &[u8],
    _src: &[u8],
    _out: &mut [u8],
) -> (usize, usize) {
    (0, 0)
}

/// No kernel here.
pub(super) const fn expand_checked(
    _: Level,
    _mask: &[u8],
    _lits: &[u8],
    _unmasked: super::Unmasked,
    _out: &mut [core::mem::MaybeUninit<u8>],
) -> Option<bool> {
    None
}

pub(super) const fn expands_words(_: Level) -> bool {
    false
}

pub(super) const fn expand_words(
    _: Level,
    _mask: &[[u8; 8]],
    _lits: &[u8],
    _used: usize,
    _unmasked: super::Unmasked,
    _out: &mut [[core::mem::MaybeUninit<u8>; 64]],
) -> (usize, usize) {
    (0, 0)
}

/// # Safety
/// `dst_bytes` must be valid for `words_rev.len() * 2` byte writes.
pub(super) unsafe fn reverse_copy_u16_le(_: Level, words_rev: &[u16], dst_bytes: *mut u8) {
    // SAFETY: the caller's contract.
    unsafe { super::reverse_copy_u16_le_scalar(words_rev, dst_bytes) }
}

pub(super) fn count_pop01238_bytes(_: Level, bytes: &[u8], flip: u8) -> [usize; 5] {
    super::count_pop01238_bytes_scalar(bytes, flip)
}

/// Fixed-width cost rows.
pub(super) const DP_TRIANGULAR_ROWS: bool = false;

pub(super) fn packed_dp_available(_: Level) -> bool {
    false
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

#[expect(clippy::too_many_arguments)]
pub(super) fn dp_sweep_row(
    _: Level,
    _row: &mut [f32],
    _prow: &mut [core::mem::MaybeUninit<u16>],
    _jcap: usize,
    _border: &[usize],
    _bmax: usize,
    _a_coeff: &[f32],
    _tc1: f32,
    _dpt: &[f32],
    _stride: usize,
) -> bool {
    false
}

/// # Safety
/// The contract of `simd::dp_double_row_simd`.
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn dp_double_row<const TRI: bool>(
    _: Level,
    _cost: &mut [core::mem::MaybeUninit<f32>],
    _w: usize,
    _nrow_off: usize,
    _jlo: usize,
    _jhi2: usize,
    _t0: usize,
    _pp: usize,
    _a0: f32,
    _tcz: f32,
    _dp0: &[f32],
) -> bool {
    false
}

/// Per-thread level caps for tests and the offline oracle: there is only one level.
#[cfg(all(any(test, feature = "oracle"), feature = "std"))]
pub(crate) mod level_caps {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::Level;

    /// Every level this CPU runs.
    pub(crate) fn levels() -> Vec<Level> {
        vec![super::level()]
    }

    pub(in crate::simd) fn set_cap(_: Level) {}

    /// Whether a fused root merge ran since the last call: never, on this arch.
    #[cfg(test)]
    pub(crate) fn take_used_fusion() -> bool {
        false
    }
}
