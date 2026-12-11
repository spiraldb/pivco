// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! SIMD wavelet-tree decode merge, flat-subtree pack/unpack, encoder partition, LUT, histogram,
//! and 32-lane static byte-rANS kernels adapted from Marcin Żukowski's Apache-2.0 `pivco-huffman`
//! (`src/prims/`):
//! - `aarch64` NEON: 64B/iter `vcntq` popcount, 1-iter software-pipelined `SABD` two-table
//!   `vqtbl2q` merges, 64B/iter table-free `vqtbl1q` `merge_cst_cst`, `d in 2..=8` flat pack and
//!   unpack (including 16-wide `ryg` `d = 7`), 16-register 256-entry LUT gather, node-specialized
//!   encoder partitions (`build_bitmap_ge_neon`, `partition_one_side_neon`, `p16rev`
//!   `partition_ranks_neon`), 32-lane byte-rANS encode/decode, and 8-stripe histogram.
//! - `x86_64` runtime-dispatched: `AVX-512` (`VPEXPANDB`, `VPCOMPRESSB`, `VPMULTISHIFTQB`,
//!   `VPERMI2B`, `VPOPCNTQ`, gather rANS, and `GFNI`+`BITALG` histogram) and `AVX2` (`+ POPCNT`).
//! - Portable bounded scalar fallbacks on all other targets.

use alloc::vec::Vec;
use core::mem::MaybeUninit;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86;
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86_512;
#[cfg(target_arch = "x86_64")]
mod x86_dp;

/// Writes `map_out(src[i])` into `dst[i]` for every `i`, using a loop compiled for the widest
/// vector unit available so widening (`u8` to `u64`) and narrowing conversions vectorize.
#[inline]
pub(crate) fn map_into<In, Out, F>(dst: &mut [MaybeUninit<Out>], src: &[In], map_out: F)
where
    In: Copy + Into<u64>,
    F: Fn(u64) -> Out,
{
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set.
            unsafe { x86_512::map_into(dst, src, map_out) };
            return;
        }
        if feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2`.
            unsafe { x86::map_into(dst, src, map_out) };
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        d.write(map_out(s.into()));
    }
}

/// Trailing readable slack bytes required behind child merge buffers so full-width vector loads
/// (64 bytes with AVX-512) never read out of bounds or drop out of the fast loop.
pub(crate) const MERGE_OVERREAD: usize = 64;

/// Minimum trailing slack bytes needed by the active SIMD merge kernels on this CPU.
#[inline]
fn target_overread() -> usize {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        16
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            64
        } else if feats.avx2 && feats.popcnt {
            16
        } else {
            0
        }
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        0
    }
}

/// Zeroes `overread` trailing slack bytes with fixed-width stores so LLVM avoids calling `memset`.
///
/// # Safety
/// `ptr` must be valid for writes of `overread` bytes.
#[inline]
unsafe fn zero_overread(ptr: *mut MaybeUninit<u8>, overread: usize) {
    #[cfg(target_arch = "x86_64")]
    match overread {
        16 => {
            // SAFETY: caller guarantees `16` writable bytes at `ptr`.
            unsafe { ptr.write_bytes(0, 16) };
            return;
        }
        64 => {
            // SAFETY: caller guarantees `64` writable bytes at `ptr`.
            unsafe { ptr.write_bytes(0, 64) };
            return;
        }
        _ => {}
    }
    // SAFETY: caller guarantees `overread` writable bytes at `ptr`.
    unsafe { ptr.write_bytes(0, overread) };
}

/// Allocates a `Vec<MaybeUninit<u8>>` of `len` bytes without zero-filling it.
#[inline]
pub(crate) fn alloc_uninit_u8_vec(len: usize) -> Vec<MaybeUninit<u8>> {
    let mut v = Vec::with_capacity(len);
    // SAFETY: `MaybeUninit<u8>` requires no initialization and capacity >= len.
    unsafe { v.set_len(len) };
    v
}

/// Grows `v` to at least `needed` bytes without zero-filling the newly exposed elements.
#[inline]
pub(crate) fn grow_uninit_u8_vec(v: &mut Vec<MaybeUninit<u8>>, needed: usize) {
    if v.len() < needed {
        v.reserve(needed - v.len());
        // SAFETY: `MaybeUninit<u8>` requires no initialization and capacity >= needed.
        unsafe { v.set_len(needed) };
    }
}

/// Mutable byte buffer that may start uninitialized and tracks a contiguous initialized span
/// `buf[init.start..init.end]`.
///
/// Invariant: `self.init.start <= self.init.end <= self.buf.len()`, and every byte in
/// `self.buf[self.init.start..self.init.end]` is initialized.
///
/// Because no method exposes `&mut [MaybeUninit<u8>]` to safe callers, converting `&mut [u8]` into
/// [`UninitMut`] is sound even in `#![forbid(unsafe_code)]` modules.
pub(crate) struct UninitMut<'a> {
    buf: &'a mut [MaybeUninit<u8>],
    init: core::ops::Range<usize>,
}

impl<'a> UninitMut<'a> {
    #[inline]
    pub(crate) fn from_uninit(buf: &'a mut [MaybeUninit<u8>]) -> Self {
        Self { buf, init: 0..0 }
    }

    #[inline]
    pub(crate) fn from_init(slice: &'a mut [u8]) -> Self {
        let len = slice.len();
        // SAFETY: `MaybeUninit<u8>` has identical layout to `u8`, and `UninitMut` only allows
        // writing initialized `u8` values so `slice` can never become uninitialized.
        let buf = unsafe {
            core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<MaybeUninit<u8>>(), len)
        };
        Self { buf, init: 0..len }
    }

    #[inline]
    pub(crate) fn empty() -> Self {
        Self {
            buf: &mut [],
            init: 0..0,
        }
    }

    /// Runs `f` on `&mut self.buf[off..]`, propagating the child's initialized span back into
    /// `self.init`.
    #[inline]
    pub(crate) fn with_tail<R>(
        &mut self,
        off: usize,
        f: impl FnOnce(&mut UninitMut<'_>) -> R,
    ) -> R {
        let mut sub = UninitMut {
            buf: &mut self.buf[off..],
            init: self.init.start.saturating_sub(off)..self.init.end.saturating_sub(off),
        };
        let ret = f(&mut sub);
        let child_start = off + sub.init.start;
        let child_end = off + sub.init.end;
        if self.init.start <= child_start && child_start <= self.init.end {
            self.init = self.init.start..self.init.end.max(child_end);
        } else {
            self.init = child_start..child_end;
        }
        ret
    }

    /// Runs `f` on `&mut self.buf[off..]` as scratch without disturbing `self.init`.
    #[inline]
    pub(crate) fn with_scratch_tail<R>(
        &mut self,
        off: usize,
        f: impl FnOnce(&mut UninitMut<'_>) -> R,
    ) -> R {
        let mut sub = UninitMut {
            buf: &mut self.buf[off..],
            init: self.init.start.saturating_sub(off)..self.init.end.saturating_sub(off),
        };
        f(&mut sub)
    }

    /// Runs `f` on `&mut self.buf[..len]` as scratch without touching `self.buf[len..]` or
    /// disturbing `self.init`.
    #[inline]
    pub(crate) fn with_scratch_prefix<R>(
        &mut self,
        len: usize,
        f: impl FnOnce(&mut UninitMut<'_>) -> R,
    ) -> R {
        let mut sub = UninitMut {
            buf: &mut self.buf[..len],
            init: self.init.start.min(len)..self.init.end.min(len),
        };
        f(&mut sub)
    }

    /// Returns the number of contiguous initialized bytes starting at `off` (0 if `off` is
    /// outside `self.init`).
    #[inline]
    fn init_len_from(&self, off: usize) -> usize {
        if self.init.start <= off && off <= self.init.end {
            self.init.end - off
        } else {
            0
        }
    }

    /// Returns the initialized prefix starting at index `0` (empty if `self.init.start > 0`).
    #[inline]
    pub(crate) fn init_slice(&self) -> &[u8] {
        self.init_slice_from(0)
    }

    /// Returns the contiguous initialized slice starting at `off` (empty if `off` is outside
    /// `self.init`).
    #[inline]
    pub(crate) fn init_slice_from(&self, off: usize) -> &[u8] {
        let len = self.init_len_from(off);
        if len == 0 {
            return &[];
        }
        // SAFETY: `self.init.start <= off < off + len == self.init.end <= self.buf.len()`, and
        // `UninitMut`'s invariant guarantees every byte in `self.buf[self.init]` is initialized.
        unsafe { core::slice::from_raw_parts(self.buf.as_ptr().add(off).cast::<u8>(), len) }
    }

    /// Consumes `self` and returns the initialized prefix starting at index `0`.
    #[inline]
    pub(crate) fn into_init_slice(self) -> &'a [u8] {
        let len = self.init_len_from(0);
        if len == 0 {
            return &[];
        }
        // SAFETY: `0..len` is within `self.buf` and guaranteed initialized by `UninitMut`.
        unsafe { core::slice::from_raw_parts(self.buf.as_ptr().cast::<u8>(), len) }
    }

    /// Records that `self.buf[..k]` was just initialized and ensures up to `target_overread()`
    /// trailing bytes are initialized (zeroing only if not already covered by `self.init`).
    #[inline]
    fn finish_write(&mut self, k: usize) {
        let overread = target_overread();
        let end = (k + overread).min(self.buf.len());
        if self.init.start <= k && end <= self.init.end {
            self.init = 0..self.init.end;
            return;
        }
        if overread > 0 && k + overread <= self.buf.len() {
            // SAFETY: `k + overread <= self.buf.len()`.
            unsafe { zero_overread(self.buf.as_mut_ptr().add(k), overread) };
        } else if k < end {
            // SAFETY: `k < end <= self.buf.len()`.
            unsafe { self.buf.as_mut_ptr().add(k).write_bytes(0, end - k) };
        }
        self.init = 0..end;
    }

    /// Fills the first `len` bytes with `val` and initializes up to [`MERGE_OVERREAD`] trailing
    /// slack bytes.
    #[inline]
    pub(crate) fn fill_prefix(&mut self, len: usize, val: u8) {
        self.buf[..len].fill(MaybeUninit::new(val));
        self.finish_write(len);
    }
}

/// Bytes past `len` reserved in [`partition_ranks_by_pivot`]'s left and right outputs so 64-wide
/// SIMD kernels can store whole vectors.
pub(crate) const PARTITION_SLACK: usize = 64;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[repr(align(16))]
struct AlignedI8Table([[i8; 16]; 256]);

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
#[repr(align(16))]
struct AlignedU8Table16([[u8; 16]; 256]);

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
#[repr(align(32))]
struct AlignedU8Table32([[u8; 32]; 256]);

#[repr(align(16))]
struct AlignedU8Table8([[u8; 8]; 256]);

/// Low-byte shuffle table for NEON 2-source 16-byte merge (`src = {R16, L16}`), folded with
/// [`G_MERGE_SHUF1`] via `vabdq_s8(|shuf0 - shuf1|)`.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
static G_MERGE_SHUF0: AlignedI8Table = build_merge_shuf0();

/// High-byte shuffle table for NEON 2-source 16-byte merge (`src = {R16, L16}`).
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
static G_MERGE_SHUF1: AlignedI8Table = build_merge_shuf1();

/// Low-byte shuffle table for `x86_64` AVX2 PSHUFB-complement + OR merge (`x86.h:120`):
/// bytes `0..8` hold `r_idx` (for bit=1) or `255 - l_idx` (for bit=0, MSB=1 zeroes in `pshufb`);
/// bytes `8..16` replicate `popcnt(m_lo)`.
#[cfg(target_arch = "x86_64")]
static X86_MERGE_SHUF0: AlignedU8Table16 = build_x86_merge_shuf0();

/// High-byte shuffle table for `x86_64` AVX2 PSHUFB-complement + OR merge (`x86.h:121`):
/// bytes `0..8` hold `r_idx` (for bit=1) or `247 - l_idx` (for bit=0); adding `popcnt(m_lo)` yields
/// `pop + r_idx` for bit=1 and `255 - ((8 - pop) + l_idx)` for bit=0 so `^ 0xFF` indexes `L16`.
#[cfg(target_arch = "x86_64")]
static X86_MERGE_SHUF1: AlignedU8Table8 = build_x86_merge_shuf1();

/// Expands 1 byte (`8` bits) into `8` mask bytes (`0xFF` if bit is `1`, `0x00` if `0`).
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
static MERGE_BITS_TAB: AlignedU8Table8 = build_merge_bits_tab();

/// Low-half `p16rev` partition shuffle table (`0..8` packed from both ends of a 16-byte lane).
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
static P16REV_TABA: AlignedU8Table16 = build_p16rev_taba();

/// High-half `p16rev` partition shuffle table (`8..16` packed around the middle of a 32-byte row).
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
static P16REV_TABB0: AlignedU8Table32 = build_p16rev_tabb0();

/// Compresses the indices `0..8` where `(mask >> j) & 1 == 0` (left partition).
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    target_arch = "x86_64"
))]
static COMPRESS_LEFT_TAB: AlignedU8Table8 = build_compress_tab(false);

/// Compresses the indices `0..8` where `(mask >> j) & 1 == 1` (right partition).
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    target_arch = "x86_64"
))]
static COMPRESS_RIGHT_TAB: AlignedU8Table8 = build_compress_tab(true);

/// Precomputed byte popcount table (`0..=8`), avoiding GPR->SIMD round-trips on `aarch64`.
static POPCNT8: [u8; 256] = build_popcnt8();

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const fn build_merge_shuf0() -> AlignedI8Table {
    let mut tab = [[0i8; 16]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut pop = 0i8;
        let mut bit = 0usize;
        while bit < 8 {
            if ((mask >> bit) & 1) != 0 {
                tab[mask][bit] = pop;
                pop += 1;
            } else {
                tab[mask][bit] = -16 - (bit as i8) + pop;
            }
            bit += 1;
        }
        let mut hi = 8usize;
        while hi < 16 {
            tab[mask][hi] = pop;
            hi += 1;
        }
        mask += 1;
    }
    AlignedI8Table(tab)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const fn build_merge_shuf1() -> AlignedI8Table {
    let mut tab = [[0i8; 16]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut pop = 0i8;
        let mut bit = 0usize;
        while bit < 8 {
            if ((mask >> bit) & 1) != 0 {
                tab[mask][bit + 8] = -pop;
                pop += 1;
            } else {
                let val = -16 - (bit as i8) + pop;
                tab[mask][bit + 8] = 8 - val;
            }
            bit += 1;
        }
        mask += 1;
    }
    AlignedI8Table(tab)
}

#[cfg(target_arch = "x86_64")]
const fn build_x86_merge_shuf0() -> AlignedU8Table16 {
    let mut tab = [[0u8; 16]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut rset = 0u8;
        let mut rclr = 0u8;
        let mut bit = 0usize;
        while bit < 8 {
            if ((mask >> bit) & 1) != 0 {
                tab[mask][bit] = rset;
                rset += 1;
            } else {
                tab[mask][bit] = 255u8 - rclr;
                rclr += 1;
            }
            bit += 1;
        }
        let mut hi = 8usize;
        while hi < 16 {
            tab[mask][hi] = rset;
            hi += 1;
        }
        mask += 1;
    }
    AlignedU8Table16(tab)
}

#[cfg(target_arch = "x86_64")]
const fn build_x86_merge_shuf1() -> AlignedU8Table8 {
    let mut tab = [[0u8; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut rset = 0u8;
        let mut rclr = 0u8;
        let mut bit = 0usize;
        while bit < 8 {
            if ((mask >> bit) & 1) != 0 {
                tab[mask][bit] = rset;
                rset += 1;
            } else {
                tab[mask][bit] = 247u8 - rclr;
                rclr += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    AlignedU8Table8(tab)
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
const fn build_merge_bits_tab() -> AlignedU8Table8 {
    let mut tab = [[0u8; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut bit = 0usize;
        while bit < 8 {
            tab[mask][bit] = if ((mask >> bit) & 1) != 0 { 0xFF } else { 0x00 };
            bit += 1;
        }
        mask += 1;
    }
    AlignedU8Table8(tab)
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
const fn build_p16rev_taba() -> AlignedU8Table16 {
    let mut tab = [[0u8; 16]; 256];
    let mut m0 = 0usize;
    while m0 < 256 {
        let mut lp = 0usize;
        let mut rp = 15usize;
        let mut k = 0usize;
        while k < 8 {
            if ((m0 >> k) & 1) != 0 {
                tab[m0][rp] = k as u8;
                rp = rp.wrapping_sub(1);
            } else {
                tab[m0][lp] = k as u8;
                lp += 1;
            }
            k += 1;
        }
        m0 += 1;
    }
    AlignedU8Table16(tab)
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
const fn build_p16rev_tabb0() -> AlignedU8Table32 {
    let mut tab = [[0u8; 32]; 256];
    let mut m1 = 0usize;
    while m1 < 256 {
        let mut lp = 8usize;
        let mut rp = 15usize;
        let mut k = 0usize;
        while k < 8 {
            if ((m1 >> k) & 1) != 0 {
                tab[m1][rp] = (8 + k) as u8;
                rp = rp.wrapping_sub(1);
            } else {
                tab[m1][lp] = (8 + k) as u8;
                lp += 1;
            }
            k += 1;
        }
        m1 += 1;
    }
    AlignedU8Table32(tab)
}

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    target_arch = "x86_64"
))]
const fn build_compress_tab(want_one: bool) -> AlignedU8Table8 {
    let mut tab = [[0u8; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut out_idx = 0usize;
        let mut bit = 0usize;
        while bit < 8 {
            let is_one = ((mask >> bit) & 1) != 0;
            if is_one == want_one {
                tab[mask][out_idx] = bit as u8;
                out_idx += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    AlignedU8Table8(tab)
}

const fn build_popcnt8() -> [u8; 256] {
    let mut tab = [0u8; 256];
    let mut mask = 0usize;
    while mask < 256 {
        tab[mask] = (mask as u8).count_ones() as u8;
        mask += 1;
    }
    tab
}

/// Counts set bits in the first `bit_len` bits of `bm`.
#[inline]
pub(crate) fn popcount_bits(bm: &[u8], bit_len: usize) -> usize {
    assert!(
        bm.len() >= bit_len.div_ceil(8),
        "bitmap too short for bit_len={bit_len}"
    );
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // `popcount_bits_neon` accumulates into 8 `u16` lanes (each <= 65,535 -> safe up to
        // 524,280 bits) and widens horizontally via `vaddlvq_u16` (`u32`).
        if (128..=524_280).contains(&bit_len) {
            // SAFETY: `cfg` guarantees NEON; `bm` has at least `ceil(bit_len / 8)` bytes.
            return unsafe { neon::popcount_bits_neon(bm, bit_len) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512_vpopcnt {
            // SAFETY: Runtime CPUID verified `avx512f+bw+vpopcntdq`; `bm` covers `bit_len` bits.
            return unsafe { x86_512::popcount_bits_avx512(bm, bit_len) };
        }
        if bit_len >= 512 && feats.avx2 && feats.popcnt {
            // SAFETY: Runtime CPUID verified `avx2+popcnt`; `bm` covers `bit_len` bits.
            return unsafe { x86::popcount_bits_avx2(bm, bit_len) };
        }
        if feats.popcnt {
            // SAFETY: Runtime CPUID verified `popcnt`; `bm` covers `bit_len` bits.
            return unsafe { x86::popcount_bits_popcnt(bm, bit_len) };
        }
    }
    popcount_bits_scalar(bm, bit_len)
}

/// Portable scalar implementation of [`popcount_bits`].
#[inline]
fn popcount_bits_scalar(bm: &[u8], bit_len: usize) -> usize {
    assert!(
        bm.len() >= bit_len.div_ceil(8),
        "bitmap too short for bit_len={bit_len}"
    );
    let full_bytes = bit_len >> 3;
    let rem_bits = bit_len & 7;
    let mut sum = 0usize;
    let (u64_chunks, tail) = bm[..full_bytes].as_chunks::<8>();
    for &chunk in u64_chunks {
        sum += u64::from_le_bytes(chunk).count_ones() as usize;
    }
    for &byte in tail {
        sum += usize::from(POPCNT8[usize::from(byte)]);
    }
    if rem_bits > 0 {
        let mask = (1u8 << rem_bits) - 1;
        sum += usize::from(POPCNT8[usize::from(bm[full_bytes] & mask)]);
    }
    sum
}

/// Raw-pointer inner dispatcher for bounded 2-way merge (`left` or `right` may alias `out`).
///
/// Returns `rc`, the exact number of `1`-bits in `bm[0..k]`. Reads from `l_base` and `r_base`
/// are clamped to `l_len` and `r_len` (substituting `0` once exhausted).
///
/// # Safety
/// - `bm.len() >= k.div_ceil(8)`.
/// - `out_ptr` must be valid for writes of `k` bytes.
/// - `l_base` must be valid for reads of `l_len` bytes (if `l_len > 0`).
/// - `r_base` must be valid for reads of `r_len` bytes (if `r_len > 0`).
/// - If `l_base` or `r_base` aliases `out_ptr`, both pointers must share provenance over the
///   underlying buffer.
#[inline]
unsafe fn merge_vec_vec_raw(
    bm: &[u8],
    k: usize,
    l_base: *const u8,
    l_len: usize,
    r_base: *const u8,
    r_len: usize,
    out_ptr: *mut u8,
) -> usize {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if l_len >= 16 && r_len >= 16 {
            // SAFETY: Preconditions guarantee valid ranges and `cfg` guarantees NEON.
            return unsafe {
                neon::merge_vec_vec_neon(bm, k, l_base, l_len, r_base, r_len, out_ptr)
            };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set; preconditions as above.
            return unsafe {
                x86_512::merge_vec_vec_avx512(bm, k, l_base, l_len, r_base, r_len, out_ptr)
            };
        }
        if l_len >= 16 && r_len >= 16 && feats.avx2 && feats.popcnt {
            // SAFETY: Runtime CPUID verified `avx2+popcnt`; preconditions as above.
            return unsafe {
                x86::merge_vec_vec_avx2(bm, k, l_base, l_len, r_base, r_len, out_ptr)
            };
        }
    }
    // SAFETY: Caller upholds slice/pointer bounds; reads are clamped to `l_len` and `r_len`.
    unsafe { merge_vec_vec_tail_raw(bm, 0, k, l_base, 0, l_len, r_base, 0, r_len, out_ptr) }
}

#[inline]
#[expect(clippy::too_many_arguments)]
unsafe fn merge_vec_vec_tail_raw(
    bm: &[u8],
    mut idx: usize,
    k: usize,
    l_base: *const u8,
    mut lc: usize,
    l_len: usize,
    r_base: *const u8,
    mut rc: usize,
    r_len: usize,
    out_ptr: *mut u8,
) -> usize {
    while idx < k {
        // SAFETY: `idx < k` implies `(idx >> 3) < k.div_ceil(8) <= bm.len()`.
        let bit = (unsafe { *bm.get_unchecked(idx >> 3) } >> (idx & 7)) & 1;
        if bit != 0 {
            let val = if rc < r_len {
                // SAFETY: `rc < r_len` and caller guarantees `r_base` is valid for `r_len` reads.
                unsafe { *r_base.add(rc) }
            } else {
                0
            };
            // SAFETY: `idx < k` and caller guarantees `out_ptr` is valid for `k` writes.
            unsafe { *out_ptr.add(idx) = val };
            rc += 1;
        } else {
            let val = if lc < l_len {
                // SAFETY: `lc < l_len` and caller guarantees `l_base` is valid for `l_len` reads.
                unsafe { *l_base.add(lc) }
            } else {
                0
            };
            // SAFETY: `idx < k` and caller guarantees `out_ptr` is valid for `k` writes.
            unsafe { *out_ptr.add(idx) = val };
            lc += 1;
        }
        idx += 1;
    }
    rc
}

/// Bottom-up 2-way merge where both `left` and `right` are disjoint decoded symbol buffers.
///
/// Writes `k` merged bytes to `out[..k]` and returns `rc`, the count of `1`-bits in `bm[0..k]`.
/// Reads beyond `left.len()` or `right.len()` are clamped to `0`.
#[inline]
pub(crate) fn merge_vec_vec(
    bm: &[u8],
    k: usize,
    left: &[u8],
    right: &[u8],
    out: &mut [u8],
) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    let out = &mut out[..k];
    // SAFETY: Disjoint slices; `bm` covers `k` bits, `out` has length `k`, and reads clamp to
    // `left.len()` and `right.len()`.
    unsafe {
        merge_vec_vec_raw(
            bm,
            k,
            left.as_ptr(),
            left.len(),
            right.as_ptr(),
            right.len(),
            out.as_mut_ptr(),
        )
    }
}

/// In-place 2-way merge on [`UninitMut`] where `left` resides at `buf[k_right..]` and `right` is a
/// separate initialized slice, writing the merged `k` symbols to `buf[..k]` and returning `rc`,
/// the count of `1`-bits in `bm[0..k]`.
#[inline]
pub(crate) fn merge_vec_vec_in_place_left_uninit(
    bm: &[u8],
    k: usize,
    k_right: usize,
    right: &[u8],
    buf: &mut UninitMut<'_>,
) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    assert!(
        buf.buf.len() >= k,
        "in-place left buffer too short for k={k}"
    );
    let l_off = k_right.min(buf.buf.len());
    let l_len = buf.init_len_from(l_off);
    let out_ptr = buf.buf.as_mut_ptr().cast::<u8>();
    // SAFETY: `l_off <= buf.buf.len()`, `out_ptr` is valid for `k <= buf.buf.len()` writes,
    // `l_base` shares `out_ptr`'s provenance over `buf.buf` with `l_len` guaranteed-initialized
    // bytes, `right` is an initialized slice, and `merge_vec_vec_raw` writes all `k` bytes of
    // `out_ptr[..k]`.
    let rc = unsafe {
        let l_base = out_ptr.add(l_off).cast_const();
        merge_vec_vec_raw(bm, k, l_base, l_len, right.as_ptr(), right.len(), out_ptr)
    };
    buf.finish_write(k);
    rc
}

/// In-place 2-way merge on [`UninitMut`] where `right` resides at `buf[k_left..]` and `left` is a
/// separate initialized slice, writing the merged `k` symbols to `buf[..k]` and returning `rc`,
/// the count of `1`-bits in `bm[0..k]`.
#[inline]
pub(crate) fn merge_vec_vec_in_place_right_uninit(
    bm: &[u8],
    k: usize,
    left: &[u8],
    k_left: usize,
    buf: &mut UninitMut<'_>,
) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    assert!(
        buf.buf.len() >= k,
        "in-place right buffer too short for k={k}"
    );
    let r_off = k_left.min(buf.buf.len());
    let r_len = buf.init_len_from(r_off);
    let out_ptr = buf.buf.as_mut_ptr().cast::<u8>();
    // SAFETY: `r_off <= buf.buf.len()`, `out_ptr` is valid for `k <= buf.buf.len()` writes,
    // `r_base` shares `out_ptr`'s provenance over `buf.buf` with `r_len` guaranteed-initialized
    // bytes, `left` is an initialized slice, and `merge_vec_vec_raw` writes all `k` bytes of
    // `out_ptr[..k]`.
    let rc = unsafe {
        let r_base = out_ptr.add(r_off).cast_const();
        merge_vec_vec_raw(bm, k, left.as_ptr(), left.len(), r_base, r_len, out_ptr)
    };
    buf.finish_write(k);
    rc
}
/// In-place 2-way merge where `left` resides at `buf[k_right..]` and `right` is a separate
/// buffer, writing the merged `k` symbols to `buf[..k]` and returning `rc`, the count of `1`-bits
/// in `bm[0..k]`.
#[cfg(test)]
#[inline]
pub(crate) fn merge_vec_vec_in_place_left(
    bm: &[u8],
    k: usize,
    k_right: usize,
    right: &[u8],
    buf: &mut [u8],
) -> usize {
    merge_vec_vec_in_place_left_uninit(bm, k, k_right, right, &mut UninitMut::from_init(buf))
}

/// In-place 2-way merge where `right` resides at `buf[k_left..]` and `left` is a separate buffer,
/// writing the merged `k` symbols to `buf[..k]` and returning `rc`, the count of `1`-bits in
/// `bm[0..k]`.
#[cfg(test)]
#[inline]
pub(crate) fn merge_vec_vec_in_place_right(
    bm: &[u8],
    k: usize,
    left: &[u8],
    k_left: usize,
    buf: &mut [u8],
) -> usize {
    merge_vec_vec_in_place_right_uninit(bm, k, left, k_left, &mut UninitMut::from_init(buf))
}

/// Raw-pointer inner dispatcher for bounded constant-plus-vector merge:
/// - `INVERT == false`: `0 -> cst_sym`, `1 -> v_base` (`merge_cst_vec`, returns `1`-bit count)
/// - `INVERT == true`:  `0 -> v_base`, `1 -> cst_sym` (`merge_vec_cst`, returns `0`-bit count)
///
/// # Safety
/// Same bounds and tail-aliasing provenance invariants as [`merge_vec_vec_raw`].
/// `vector_count` is only a density hint; source reads always clamp to `v_len`.
#[inline]
unsafe fn merge_cst_side_raw<const INVERT: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    v_len: usize,
    vector_count: usize,
    out_ptr: *mut u8,
) -> usize {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if v_len >= 16 {
            // SAFETY: Preconditions guarantee valid ranges and `cfg` guarantees NEON.
            return unsafe {
                neon::merge_cst_side_neon::<INVERT>(
                    bm,
                    k,
                    cst_sym,
                    v_base,
                    v_len,
                    vector_count.saturating_mul(8) < k,
                    out_ptr,
                )
            };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set; preconditions as above.
            return unsafe {
                x86_512::merge_cst_side_avx512::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr)
            };
        }
        if v_len >= 16 && feats.avx2 && feats.popcnt {
            // SAFETY: Runtime CPUID verified `avx2+popcnt`; preconditions as above.
            return unsafe {
                // The branch per bitmap word pays off only at very low density
                // on AVX2; moderately sparse nodes keep the unrolled dense loop.
                if vector_count.saturating_mul(64) < k && k >= 256 {
                    x86::merge_cst_side_sparse_avx2::<INVERT>(
                        bm, k, cst_sym, v_base, v_len, out_ptr,
                    )
                } else {
                    x86::merge_cst_side_avx2::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr)
                }
            };
        }
    }
    let _ = vector_count;
    // SAFETY: Caller upholds slice/pointer bounds; reads from `v_base` are clamped to `v_len`.
    unsafe { merge_cst_side_tail_raw::<INVERT>(bm, 0, k, cst_sym, v_base, 0, v_len, out_ptr) }
}

#[inline]
#[expect(clippy::too_many_arguments)]
unsafe fn merge_cst_side_tail_raw<const INVERT: bool>(
    bm: &[u8],
    mut idx: usize,
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    mut vc: usize,
    v_len: usize,
    out_ptr: *mut u8,
) -> usize {
    while idx < k {
        // SAFETY: `idx < k` implies `(idx >> 3) < k.div_ceil(8) <= bm.len()`.
        let bit = ((unsafe { *bm.get_unchecked(idx >> 3) } >> (idx & 7)) & 1) != 0;
        let take_vec = bit ^ INVERT;
        if take_vec {
            let val = if vc < v_len {
                // SAFETY: `vc < v_len` and caller guarantees `v_base` is valid for `v_len` reads.
                unsafe { *v_base.add(vc) }
            } else {
                0
            };
            // SAFETY: `idx < k` and caller guarantees `out_ptr` is valid for `k` writes.
            unsafe { *out_ptr.add(idx) = val };
            vc += 1;
        } else {
            // SAFETY: `idx < k` and caller guarantees `out_ptr` is valid for `k` writes.
            unsafe { *out_ptr.add(idx) = cst_sym };
        }
        idx += 1;
    }
    vc
}

/// Bottom-up merge where `left` is a constant leaf symbol `cst0` and `right` is a decoded buffer
/// `vec_right`, returning `vc`, the count of `1`-bits in `bm[0..k]`.
#[inline]
pub(crate) fn merge_cst_vec(
    bm: &[u8],
    k: usize,
    cst0: u8,
    vec_right: &[u8],
    out: &mut [u8],
) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    let out = &mut out[..k];
    // SAFETY: Disjoint slices; `bm` covers `k` bits, `out` has length `k`, and reads clamp to
    // `vec_right.len()`.
    unsafe {
        merge_cst_side_raw::<false>(
            bm,
            k,
            cst0,
            vec_right.as_ptr(),
            vec_right.len(),
            k,
            out.as_mut_ptr(),
        )
    }
}

/// In-place `merge_cst_vec` on [`UninitMut`] where `right` resides at `buf[k_left..]`, writing
/// `k` merged bytes to `buf[..k]` and returning `vc`, the count of `1`-bits in `bm[0..k]`.
#[inline]
pub(crate) fn merge_cst_vec_in_place_uninit(
    bm: &[u8],
    k: usize,
    cst0: u8,
    k_left: usize,
    buf: &mut UninitMut<'_>,
) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    assert!(
        buf.buf.len() >= k,
        "in-place cst_vec buffer too short for k={k}"
    );
    let v_off = k_left.min(buf.buf.len());
    let v_len = buf.init_len_from(v_off);
    let vector_count = k.saturating_sub(k_left);
    let out_ptr = buf.buf.as_mut_ptr().cast::<u8>();
    // SAFETY: `v_off <= buf.buf.len()`, `out_ptr` is valid for `k <= buf.buf.len()` writes,
    // `v_base` shares `out_ptr`'s provenance over `buf.buf` with `v_len` guaranteed-initialized
    // bytes, and `merge_cst_side_raw` writes all `k` bytes of `out_ptr[..k]`.
    let vc = unsafe {
        let v_base = out_ptr.add(v_off).cast_const();
        merge_cst_side_raw::<false>(bm, k, cst0, v_base, v_len, vector_count, out_ptr)
    };
    buf.finish_write(k);
    vc
}
/// In-place `merge_cst_vec` where `right` resides at `buf[k_left..]`, writing `k` merged bytes to
/// `buf[..k]` and returning `vc`, the count of `1`-bits in `bm[0..k]`.
#[cfg(test)]
#[inline]
pub(crate) fn merge_cst_vec_in_place(
    bm: &[u8],
    k: usize,
    cst0: u8,
    k_left: usize,
    buf: &mut [u8],
) -> usize {
    merge_cst_vec_in_place_uninit(bm, k, cst0, k_left, &mut UninitMut::from_init(buf))
}

/// Bottom-up merge where `left` is a decoded buffer `vec_left` and `right` is a constant leaf
/// symbol `cst1`, returning `vc`, the count of `0`-bits in `bm[0..k]`.
#[inline]
pub(crate) fn merge_vec_cst(
    bm: &[u8],
    k: usize,
    vec_left: &[u8],
    cst1: u8,
    out: &mut [u8],
) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    let out = &mut out[..k];
    // SAFETY: Disjoint slices; `bm` covers `k` bits, `out` has length `k`, and reads clamp to
    // `vec_left.len()`.
    unsafe {
        merge_cst_side_raw::<true>(
            bm,
            k,
            cst1,
            vec_left.as_ptr(),
            vec_left.len(),
            k,
            out.as_mut_ptr(),
        )
    }
}

/// In-place `merge_vec_cst` on [`UninitMut`] where `left` resides at `buf[k_right..]`, writing
/// `k` merged bytes to `buf[..k]` and returning `vc`, the count of `0`-bits in `bm[0..k]`.
#[inline]
pub(crate) fn merge_vec_cst_in_place_uninit(
    bm: &[u8],
    k: usize,
    k_right: usize,
    cst1: u8,
    buf: &mut UninitMut<'_>,
) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    assert!(
        buf.buf.len() >= k,
        "in-place vec_cst buffer too short for k={k}"
    );
    let v_off = k_right.min(buf.buf.len());
    let v_len = buf.init_len_from(v_off);
    let vector_count = k.saturating_sub(k_right);
    let out_ptr = buf.buf.as_mut_ptr().cast::<u8>();
    // SAFETY: `v_off <= buf.buf.len()`, `out_ptr` is valid for `k <= buf.buf.len()` writes,
    // `v_base` shares `out_ptr`'s provenance over `buf.buf` with `v_len` guaranteed-initialized
    // bytes, and `merge_cst_side_raw` writes all `k` bytes of `out_ptr[..k]`.
    let vc = unsafe {
        let v_base = out_ptr.add(v_off).cast_const();
        merge_cst_side_raw::<true>(bm, k, cst1, v_base, v_len, vector_count, out_ptr)
    };
    buf.finish_write(k);
    vc
}
/// In-place `merge_vec_cst` where `left` resides at `buf[k_right..]`, writing `k` merged bytes to
/// `buf[..k]` and returning `vc`, the count of `0`-bits in `bm[0..k]`.
#[cfg(test)]
#[inline]
pub(crate) fn merge_vec_cst_in_place(
    bm: &[u8],
    k: usize,
    k_right: usize,
    cst1: u8,
    buf: &mut [u8],
) -> usize {
    merge_vec_cst_in_place_uninit(bm, k, k_right, cst1, &mut UninitMut::from_init(buf))
}

/// Bottom-up merge where both children are leaf symbols (`0 -> cst0`, `1 -> cst1`).
#[inline]
pub(crate) fn merge_cst_cst(bm: &[u8], k: usize, cst0: u8, cst1: u8, out: &mut [u8]) {
    merge_cst_cst_uninit(bm, k, cst0, cst1, &mut UninitMut::from_init(&mut out[..k]));
}

/// [`merge_cst_cst`] writing into [`UninitMut`].
#[inline]
pub(crate) fn merge_cst_cst_uninit(
    bm: &[u8],
    k: usize,
    cst0: u8,
    cst1: u8,
    out: &mut UninitMut<'_>,
) {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    merge_cst_cst_into(bm, k, cst0, cst1, &mut out.buf[..k]);
    out.finish_write(k);
}

#[inline]
fn merge_cst_cst_into(bm: &[u8], k: usize, cst0: u8, cst1: u8, out: &mut [MaybeUninit<u8>]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `cfg` guarantees NEON; `bm` covers all `k` bits and `out.len() == k`.
        unsafe { neon::merge_cst_cst_neon(bm, k, cst0, cst1, out) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set; `bm` covers `k` bits and `out.len() == k`.
            unsafe {
                x86_512::merge_cst_cst_avx512(bm, k, cst0, cst1, out.as_mut_ptr().cast::<u8>());
            }
            return;
        }
        if feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2`; `bm` covers `k` bits and `out.len() == k`.
            unsafe { x86::merge_cst_cst_avx2(bm, k, cst0, cst1, out) };
            return;
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    merge_cst_cst_scalar_uninit(bm, k, cst0, cst1, out);
}

/// Portable scalar implementation of [`merge_cst_cst`].
#[cfg(test)]
#[inline]
fn merge_cst_cst_scalar(bm: &[u8], k: usize, cst0: u8, cst1: u8, out: &mut [u8]) {
    merge_cst_cst_scalar_uninit(bm, k, cst0, cst1, UninitMut::from_init(&mut out[..k]).buf);
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
fn merge_cst_cst_scalar_uninit(
    bm: &[u8],
    k: usize,
    cst0: u8,
    cst1: u8,
    out: &mut [MaybeUninit<u8>],
) {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    let out = &mut out[..k];
    let delta = cst0 ^ cst1;
    let mut pos = 0usize;
    while pos + 8 <= k {
        let row = MERGE_BITS_TAB.0[usize::from(bm[pos >> 3])];
        for bit in 0..8 {
            out[pos + bit].write(cst0 ^ (delta & row[bit]));
        }
        pos += 8;
    }
    while pos < k {
        let mb = (bm[pos >> 3] >> (pos & 7)) & 1;
        out[pos].write(if mb != 0 { cst1 } else { cst0 });
        pos += 1;
    }
}

/// Unpacks `n` packed `d`-bit codes (`d in 2..=8`) from `packed` through `c2s[0..(1 << d)]` into
/// `out[..n]`.
#[cfg(test)]
#[inline]
pub(crate) fn unpack_flat_codes(d: u8, n: usize, packed: &[u8], c2s: &[u8; 256], out: &mut [u8]) {
    unpack_flat_codes_uninit(d, n, packed, c2s, &mut UninitMut::from_init(&mut out[..n]));
}

/// [`unpack_flat_codes`] writing into [`UninitMut`].
#[inline]
pub(crate) fn unpack_flat_codes_uninit(
    d: u8,
    n: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    out: &mut UninitMut<'_>,
) {
    assert!((2..=8).contains(&d), "invalid flat subtree depth {d}");
    assert!(
        packed.len() >= (n * usize::from(d)).div_ceil(8),
        "packed flat-code buffer too short"
    );
    unpack_flat_codes_into(d, n, packed, c2s, &mut out.buf[..n]);
    out.finish_write(n);
}

#[inline]
fn unpack_flat_codes_into(
    d: u8,
    n: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    out: &mut [MaybeUninit<u8>],
) {
    if d >= 7 {
        unpack_flat_wide(d, n, packed, c2s, out);
        return;
    }
    let Some(c2s_64) = c2s.first_chunk::<64>() else {
        return;
    };
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        match d {
            2 if n >= 16 => {
                // SAFETY: `aarch64` provides NEON, `out.len() == n`, `packed` covers `n` codes.
                unsafe { neon::unpack_flat_d2_neon(n, packed, c2s_64, out) };
                return;
            }
            3 if n >= 8 => {
                // SAFETY: `aarch64` provides NEON, `out.len() == n`, `packed` covers `n` codes.
                unsafe { neon::unpack_flat_d3_neon(n, packed, c2s_64, out) };
                return;
            }
            4 if n >= 16 => {
                // SAFETY: `aarch64` provides NEON, `out.len() == n`, `packed` covers `n` codes.
                unsafe { neon::unpack_flat_d4_neon(n, packed, c2s_64, out) };
                return;
            }
            5 if n >= 8 => {
                // SAFETY: `aarch64` provides NEON, `out.len() == n`, `packed` covers `n` codes.
                unsafe { neon::unpack_flat_d5_neon(n, packed, c2s_64, out) };
                return;
            }
            6 if n >= 8 => {
                // SAFETY: `aarch64` provides NEON, `out.len() == n`, `packed` covers `n` codes.
                unsafe { neon::unpack_flat_d6_neon(n, packed, c2s_64, out) };
                return;
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set, `packed` covers `n` codes and
            // `out.len() == n`.
            unsafe {
                let ptr = out.as_mut_ptr().cast::<u8>();
                match d {
                    4 => x86_512::unpack_flat_d4_avx512(n, packed, c2s_64, ptr),
                    6 => x86_512::unpack_flat_d6_avx512(n, packed, c2s_64, ptr),
                    _ => x86_512::unpack_flat_avx512(d, n, packed, c2s_64, ptr),
                }
            }
            return;
        }
        if feats.avx2 {
            match d {
                2 if n >= 16 => {
                    // SAFETY: Runtime CPUID verified `avx2` and `out.len() == n`.
                    unsafe { x86::unpack_flat_d2_avx2(n, packed, c2s_64, out) };
                    return;
                }
                3 if n >= 32 => {
                    // SAFETY: Runtime CPUID verified `avx2` and `out.len() == n`.
                    unsafe { x86::unpack_flat_d3_avx2(n, packed, c2s_64, out) };
                    return;
                }
                4 if n >= 16 => {
                    // SAFETY: Runtime CPUID verified `avx2` and `out.len() == n`.
                    unsafe { x86::unpack_flat_d4_avx2(n, packed, c2s_64, out) };
                    return;
                }
                5 if n >= 16 => {
                    // SAFETY: Runtime CPUID verified `avx2` and `out.len() == n`.
                    unsafe { x86::unpack_flat_d5_avx2(n, packed, c2s_64, out) };
                    return;
                }
                6 if n >= 16 => {
                    // SAFETY: Runtime CPUID verified `avx2` and `out.len() == n`.
                    unsafe { x86::unpack_flat_d6_avx2(n, packed, c2s_64, out) };
                    return;
                }
                _ => {}
            }
        }
    }
    unpack_flat_codes_scalar_uninit(d, n, packed, c2s_64, out);
}

/// Depth-7 and depth-8 flat subtrees. A depth-8 subtree is the whole 256-symbol tree, so its
/// codes are bytes: an identity table makes decode a copy, and any other table a byte lookup.
#[inline]
fn unpack_flat_wide(d: u8, n: usize, packed: &[u8], c2s: &[u8; 256], out: &mut [MaybeUninit<u8>]) {
    if d == 8 {
        let codes = &packed[..n];
        if c2s.iter().enumerate().all(|(i, &s)| usize::from(s) == i) {
            // SAFETY: `codes` and `out` are non-overlapping and have length `n`.
            unsafe {
                core::ptr::copy_nonoverlapping(codes.as_ptr(), out.as_mut_ptr().cast::<u8>(), n);
            }
        } else {
            for (o, &b) in out.iter_mut().zip(codes) {
                o.write(c2s[usize::from(b)]);
            }
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if d == 7 && n >= 16 {
            // SAFETY: `aarch64` provides NEON, `packed` covers `n` codes, and `out.len() == n`.
            unsafe { neon::unpack_flat_d7_neon(n, packed, c2s, out) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set, `packed` covers `n` codes and
            // `out.len() == n`.
            unsafe {
                x86_512::unpack_flat_d7_avx512(n, packed, c2s, out.as_mut_ptr().cast::<u8>());
            }
            return;
        }
        if packed.len() >= (n * usize::from(d)).div_ceil(8) && feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2`, `packed` covers `n` codes and
            // `out.len() == n`.
            unsafe { x86::unpack_flat_d7_avx2(n, packed, c2s, out) };
            return;
        }
    }
    unpack_flat_wide_scalar_uninit(d, n, packed, c2s, out);
}

#[cfg(test)]
fn unpack_flat_wide_scalar(d: u8, n: usize, packed: &[u8], c2s: &[u8; 256], out: &mut [u8]) {
    unpack_flat_wide_scalar_uninit(d, n, packed, c2s, UninitMut::from_init(&mut out[..n]).buf);
}

/// Scalar unpack for any depth `2..=8`, reading codes LSB-first through a 16-bit window.
fn unpack_flat_wide_scalar_uninit(
    d: u8,
    n: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    out: &mut [MaybeUninit<u8>],
) {
    assert!((2..=8).contains(&d), "invalid flat subtree depth {d}");
    assert!(
        packed.len() >= (n * usize::from(d)).div_ceil(8),
        "packed flat-code buffer too short"
    );
    let du = usize::from(d);
    let mask = (1u16 << d) - 1;
    for (i, o) in out[..n].iter_mut().enumerate() {
        let bit = i * du;
        let byte = bit >> 3;
        let lo = u16::from(packed[byte]);
        let hi = packed.get(byte + 1).copied().map_or(0, u16::from);
        let code = ((lo | (hi << 8)) >> (bit & 7)) & mask;
        o.write(c2s[usize::from(code)]);
    }
}

/// Portable scalar unpack for flat subtrees of depth `2..=6` (`2^d <= 64` symbols).
#[cfg(test)]
#[inline]
fn unpack_flat_codes_scalar(d: u8, n: usize, packed: &[u8], c2s: &[u8; 64], out: &mut [u8]) {
    unpack_flat_codes_scalar_uninit(d, n, packed, c2s, UninitMut::from_init(&mut out[..n]).buf);
}

#[inline]
fn unpack_flat_codes_scalar_uninit(
    d: u8,
    n: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [MaybeUninit<u8>],
) {
    assert!(
        (2..=6).contains(&d),
        "invalid narrow flat subtree depth {d}"
    );
    assert!(
        packed.len() >= (n * usize::from(d)).div_ceil(8),
        "packed flat-code buffer too short"
    );
    unpack_flat_tail_scalar(usize::from(d), 0, n, packed, c2s, &mut out[..n]);
}

#[inline]
fn unpack_flat_tail_scalar(
    depth: usize,
    mut idx: usize,
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [MaybeUninit<u8>],
) {
    match depth {
        2 => {
            while idx + 4 <= len {
                let byte = packed[idx >> 2];
                out[idx].write(c2s[usize::from(byte & 3)]);
                out[idx + 1].write(c2s[usize::from((byte >> 2) & 3)]);
                out[idx + 2].write(c2s[usize::from((byte >> 4) & 3)]);
                out[idx + 3].write(c2s[usize::from((byte >> 6) & 3)]);
                idx += 4;
            }
            if idx < len {
                let byte = packed[idx >> 2];
                for rem in 0..(len - idx) {
                    out[idx + rem].write(c2s[usize::from((byte >> (rem * 2)) & 3)]);
                }
            }
        }
        4 => {
            while idx + 2 <= len {
                let byte = packed[idx >> 1];
                out[idx].write(c2s[usize::from(byte & 0x0F)]);
                out[idx + 1].write(c2s[usize::from(byte >> 4)]);
                idx += 2;
            }
            if idx < len {
                out[idx].write(c2s[usize::from(packed[idx >> 1] & 0x0F)]);
            }
        }
        _ => {
            let mask = (1u64 << depth) - 1;
            while idx + 8 <= len && ((idx * depth) >> 3) + 8 <= packed.len() {
                let bp = idx * depth;
                let byte_off = bp >> 3;
                let chunk: [u8; 8] = [
                    packed[byte_off],
                    packed[byte_off + 1],
                    packed[byte_off + 2],
                    packed[byte_off + 3],
                    packed[byte_off + 4],
                    packed[byte_off + 5],
                    packed[byte_off + 6],
                    packed[byte_off + 7],
                ];
                let word = u64::from_le_bytes(chunk) >> (bp & 7);
                for slot in 0..8 {
                    let code = ((word >> (slot * depth)) & mask) as usize;
                    out[idx + slot].write(c2s[code]);
                }
                idx += 8;
            }
            let mask32 = mask as u32;
            while idx < len {
                let bp = idx * depth;
                let byte_idx = bp >> 3;
                let bit_off = bp & 7;
                let mut val = u32::from(packed[byte_idx]);
                if bit_off + depth > 8 && byte_idx + 1 < packed.len() {
                    val |= u32::from(packed[byte_idx + 1]) << 8;
                }
                if bit_off + depth > 16 && byte_idx + 2 < packed.len() {
                    val |= u32::from(packed[byte_idx + 2]) << 16;
                }
                out[idx].write(c2s[((val >> bit_off) & mask32) as usize]);
                idx += 1;
            }
        }
    }
}

/// Top-down rank partition for encoder: splits `ranks` by `rank >= pivot_rank`, writing the
/// `ceil(ranks.len() / 8)`-byte bitmap into `bm_out` and ranks only to the sides marked
/// `keep_left`/`keep_right` (as a leaf never reads its ranks). Returns `k_right`.
#[inline]
pub(crate) fn partition_ranks_for_children(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
    keep_left: bool,
    keep_right: bool,
) -> usize {
    #[cfg(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    let len = ranks.len();
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    match (keep_left, keep_right) {
        (true, true) => {
            if len >= 16
                && bm_out.len() >= len.div_ceil(8)
                && left_out.len() >= len + 8
                && right_out.len() >= len + 8
            {
                // SAFETY: `cfg` guarantees NEON and output slices have >= 8 bytes trailing slack.
                return unsafe {
                    neon::partition_ranks_neon(ranks, pivot_rank, bm_out, left_out, right_out)
                };
            }
        }
        (true, false) => {
            if bm_out.len() >= len.div_ceil(8) && left_out.len() >= len + PARTITION_SLACK {
                // SAFETY: `cfg` guarantees NEON and `left_out` holds `PARTITION_SLACK` slack.
                return unsafe {
                    neon::partition_one_side_neon::<false>(ranks, pivot_rank, bm_out, left_out)
                };
            }
        }
        (false, true) => {
            if bm_out.len() >= len.div_ceil(8) && right_out.len() >= len + PARTITION_SLACK {
                // SAFETY: `cfg` guarantees NEON and `right_out` holds `PARTITION_SLACK` slack.
                return unsafe {
                    neon::partition_one_side_neon::<true>(ranks, pivot_rank, bm_out, right_out)
                };
            }
        }
        (false, false) => {
            if len <= 524_280 && bm_out.len() >= len.div_ceil(8) {
                // SAFETY: `cfg` guarantees NEON, `len <= 524_280` prevents `u16` lane wrap, and
                // `bm_out` holds `ceil(len / 8)` bytes.
                return unsafe { neon::build_bitmap_ge_neon(ranks, pivot_rank, bm_out) };
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if len >= 64
            && bm_out.len() >= len.div_ceil(8)
            && (!keep_left || left_out.len() >= len + PARTITION_SLACK)
            && (!keep_right || right_out.len() >= len + PARTITION_SLACK)
            && feats.avx512
        {
            // SAFETY: Runtime CPUID verified the AVX-512 set, and each kept output holds
            // `PARTITION_SLACK` trailing bytes.
            return unsafe {
                match (keep_left, keep_right) {
                    (true, true) => x86_512::partition_ranks_sides_avx512::<true, true>(
                        ranks, pivot_rank, bm_out, left_out, right_out,
                    ),
                    (true, false) => x86_512::partition_ranks_sides_avx512::<true, false>(
                        ranks,
                        pivot_rank,
                        bm_out,
                        left_out,
                        &mut [],
                    ),
                    (false, true) => x86_512::partition_ranks_sides_avx512::<false, true>(
                        ranks,
                        pivot_rank,
                        bm_out,
                        &mut [],
                        right_out,
                    ),
                    (false, false) => x86_512::partition_ranks_sides_avx512::<false, false>(
                        ranks,
                        pivot_rank,
                        bm_out,
                        &mut [],
                        &mut [],
                    ),
                }
            };
        }
        if len >= 16
            && bm_out.len() >= len.div_ceil(8)
            && (!keep_left || left_out.len() >= len + 8)
            && (!keep_right || right_out.len() >= len + 8)
            && feats.avx2
            && feats.popcnt
        {
            // SAFETY: Runtime CPUID verified `avx2+popcnt`, and each kept output holds >= 8
            // trailing bytes.
            return unsafe {
                match (keep_left, keep_right) {
                    (true, true) => x86::partition_ranks_sides_avx2::<true, true>(
                        ranks, pivot_rank, bm_out, left_out, right_out,
                    ),
                    (true, false) => x86::partition_ranks_sides_avx2::<true, false>(
                        ranks,
                        pivot_rank,
                        bm_out,
                        left_out,
                        &mut [],
                    ),
                    (false, true) => x86::partition_ranks_sides_avx2::<false, true>(
                        ranks,
                        pivot_rank,
                        bm_out,
                        &mut [],
                        right_out,
                    ),
                    (false, false) => x86::partition_ranks_sides_avx2::<false, false>(
                        ranks,
                        pivot_rank,
                        bm_out,
                        &mut [],
                        &mut [],
                    ),
                }
            };
        }
    }
    match (keep_left, keep_right) {
        (true, true) => partition_ranks_sides_scalar::<true, true>(
            ranks, pivot_rank, bm_out, left_out, right_out,
        ),
        (true, false) => partition_ranks_sides_scalar::<true, false>(
            ranks, pivot_rank, bm_out, left_out, right_out,
        ),
        (false, true) => partition_ranks_sides_scalar::<false, true>(
            ranks, pivot_rank, bm_out, left_out, right_out,
        ),
        (false, false) => partition_ranks_sides_scalar::<false, false>(
            ranks, pivot_rank, bm_out, left_out, right_out,
        ),
    }
}

#[inline]
fn partition_ranks_sides_scalar<const KEEP_LEFT: bool, const KEEP_RIGHT: bool>(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    let len = ranks.len();
    let nbytes = len.div_ceil(8);
    bm_out[..nbytes].fill(0);
    let mut lc = 0usize;
    let mut rc = 0usize;
    for (idx, &rank) in ranks.iter().enumerate() {
        if rank >= pivot_rank {
            bm_out[idx >> 3] |= 1u8 << (idx & 7);
            if KEEP_RIGHT {
                right_out[rc] = rank;
            }
            rc += 1;
        } else if KEEP_LEFT {
            left_out[lc] = rank;
            lc += 1;
        }
    }
    rc
}

/// Shortest input for which the `x86_64` AVX-512 histogram beats scalar counting, including its
/// scratch allocation.
#[cfg(target_arch = "x86_64")]
const HIST_SIMD_MIN_BYTES: usize = 16 * 1024;

/// Adds the byte histogram of `bytes` into `counts` with a SIMD kernel, returning `false` (and
/// leaving `counts` untouched) when no SIMD kernel applies so the caller counts with scalar code.
#[inline]
pub(crate) fn accumulate_histogram_simd(bytes: &[u8], counts: &mut [u64; 256]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 1024 && bytes[0] <= 1 && x86::features().avx2 {
            // SAFETY: Runtime dispatch verifies AVX2. The kernel checks the entire
            // alphabet and commits saturating counts only after successful validation.
            if unsafe { x86::accumulate_boolean(bytes, counts) } {
                return true;
            }
        }
        // The vector fold uses ordinary additions. Preserve the public accumulator's
        // saturating semantics by using its scalar path when any bin could overflow.
        if bytes.len() >= HIST_SIMD_MIN_BYTES
            && x86::features().avx512_hist
            && counts
                .iter()
                .all(|&count| count <= u64::MAX - bytes.len() as u64)
        {
            // SAFETY: Runtime CPUID verified the complete histogram feature set.
            unsafe { x86_512::histogram_tail_avx512(bytes, counts) };
            return true;
        }
    }
    let _ = (bytes, counts);
    false
}

/// Writes `lut[src[i]]` into `dst[i]` and returns `true` if any written byte equals `0xFF`.
///
/// Encoders map absent symbols to `0xFF`, so the result flags a symbol that may be missing from
/// the tree. When the tree holds all 256 symbols, `0xFF` is also the last real rank, so a `true`
/// result is not proof of a missing symbol: callers must check the tree's symbol count first.
#[cfg(test)]
#[inline]
pub(crate) fn map_bytes_lut(src: &[u8], lut: &[u8; 256], dst: &mut [u8]) -> bool {
    map_bytes_lut_inner::<true>(src, lut, dst)
}

/// Writes `lut[src[i]]` into `dst[i]` without checking for `0xFF` (for full 256-leaf trees and
/// `Flat(8)` decode).
#[inline]
pub(crate) fn map_bytes_lut_unchecked(src: &[u8], lut: &[u8; 256], dst: &mut [u8]) {
    let _ = map_bytes_lut_inner::<false>(src, lut, dst);
}

#[inline]
fn map_bytes_lut_bounded_inner<const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    max_sym: u8,
    dst: &mut [u8],
) -> bool {
    assert!(dst.len() >= src.len(), "LUT output buffer too short");
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() && src.len() >= 16 && max_sym < 192 {
            if CHECK_FF {
                debug_assert!(lut[usize::from(max_sym) + 1..].iter().all(|&v| v == 0xFF));
            }
            // SAFETY: `cfg` guarantees NEON, `max_sym < 192`, `dst.len() >= src.len()`, and when
            // `CHECK_FF`, `lut` past `max_sym` is `0xFF`.
            return unsafe {
                neon::map_bytes_lut_bounded_neon::<CHECK_FF>(src, lut, max_sym, dst.as_mut_ptr())
            };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            if CHECK_FF {
                debug_assert!(lut[usize::from(max_sym) + 1..].iter().all(|&v| v == 0xFF));
            }
            // SAFETY: Runtime CPUID verified the AVX-512 set, `dst.len() >= src.len()`, and when
            // `CHECK_FF`, `lut` past `max_sym` is `0xFF`.
            return unsafe {
                x86_512::map_bytes_lut_bounded_avx512::<CHECK_FF>(src, lut, max_sym, dst)
            };
        }
        if src.len() >= 32 && feats.avx2 {
            if CHECK_FF {
                debug_assert!(lut[usize::from(max_sym) + 1..].iter().all(|&v| v == 0xFF));
            }
            // SAFETY: Runtime CPUID verified `avx2`, `dst.len() >= src.len()`, and when `CHECK_FF`,
            // `lut` past `max_sym` is `0xFF`.
            return unsafe { x86::map_bytes_lut_bounded_avx2::<CHECK_FF>(src, lut, max_sym, dst) };
        }
    }
    let _ = max_sym;
    map_bytes_lut_inner::<CHECK_FF>(src, lut, dst)
}

/// Writes `lut[src[i]]` into `dst[i]` without checking for `0xFF`, exploiting `max_sym` when every
/// byte in `src` is known to be `<= max_sym` (1-table `64B/iter` NEON shuffle for `< 64`, 2-table
/// `64B/iter` for `< 128`, 3-table `64B/iter` for `< 192`, and 48B/iter parallel NEON + GPR above).
#[inline]
pub(crate) fn map_bytes_lut_bounded(src: &[u8], lut: &[u8; 256], max_sym: u8, dst: &mut [u8]) {
    let _ = map_bytes_lut_bounded_inner::<false>(src, lut, max_sym, dst);
}

/// Writes `lut[src[i]]` into `dst[i]` and returns `true` iff any mapped byte equals `0xFF`,
/// exploiting `max_sym` (`lut[usize::from(max_sym) + 1..]` must all be `0xFF`) to use 1-table
/// (`< 64`), 2-table (`< 128`), or 3-table (`< 192`) `64B/iter` NEON shuffles, and 48B/iter
/// parallel `4 × vqtbl4q` + GPR gathers above that.
#[inline]
pub(crate) fn map_bytes_lut_checked(
    src: &[u8],
    lut: &[u8; 256],
    max_sym: u8,
    dst: &mut [u8],
) -> bool {
    map_bytes_lut_bounded_inner::<true>(src, lut, max_sym, dst)
}

/// Returns `true` iff every byte in `bytes` equals `expected`.
#[inline]
pub(crate) fn all_bytes_eq(bytes: &[u8], expected: u8) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() && bytes.len() >= 16 {
            // SAFETY: `cfg` guarantees NEON.
            return unsafe { neon::all_bytes_eq_neon(bytes, expected) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if bytes.len() >= 64 && feats.avx512 {
            // SAFETY: Runtime CPUID verified `avx512f+bw+bmi2`.
            return unsafe { x86_512::all_bytes_eq_avx512(bytes, expected) };
        }
        if bytes.len() >= 32 && feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2`.
            return unsafe { x86::all_bytes_eq_avx2(bytes, expected) };
        }
    }
    let rep = u64::from(expected) * 0x0101_0101_0101_0101;
    let (words, tail) = bytes.as_chunks::<8>();
    for chunk in words {
        if u64::from_le_bytes(*chunk) != rep {
            return false;
        }
    }
    tail.iter().all(|&b| b == expected)
}

/// Returns the index of the first byte `b` in `bytes` whose bit in `seen_bits` is `0`.
#[inline]
fn find_first_unseen(bytes: &[u8], seen_bits: &[u8; 32]) -> Option<usize> {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() && bytes.len() >= 64 {
            // SAFETY: `cfg` guarantees NEON.
            return unsafe { neon::find_first_unseen_neon(bytes, seen_bits) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 64 && x86::features().avx2 {
            // SAFETY: Runtime CPUID verified `avx2`.
            return unsafe { x86::find_first_unseen_avx2(bytes, seen_bits) };
        }
    }
    bytes
        .iter()
        .position(|&b| seen_bits[usize::from(b >> 3)] & (1u8 << (b & 7)) == 0)
}

#[inline]
fn build_seen_bits<T: Copy + PartialEq + Default>(table: &[T; 256]) -> ([u8; 32], usize, u8) {
    let zero = T::default();
    let mut seen_bits = [0u8; 32];
    let mut active = 0usize;
    let mut s0 = 0u8;
    for (sym, &v) in table.iter().enumerate() {
        if v != zero {
            seen_bits[sym >> 3] |= 1u8 << (sym & 7);
            s0 = sym as u8;
            active += 1;
        }
    }
    (seen_bits, active, s0)
}

/// Ensures every byte occurring in `bytes` has a non-zero count in `counts` by setting
/// `counts[b] = 1` for any byte `b` whose count is currently `0`.
#[inline]
pub(crate) fn patch_unseen_counts(bytes: &[u8], counts: &mut [u64; 256]) {
    let (mut seen_bits, mut active, s0) = build_seen_bits(counts);
    if active == 256 || bytes.is_empty() || (active == 1 && all_bytes_eq(bytes, s0)) {
        return;
    }
    let mut idx = 0usize;
    while let Some(rel) = find_first_unseen(&bytes[idx..], &seen_bits) {
        let start = idx + rel;
        let end = (start + 256).min(bytes.len());
        for &b in &bytes[start..end] {
            let c = &mut counts[usize::from(b)];
            if *c == 0 {
                *c = 1;
                seen_bits[usize::from(b >> 3)] |= 1u8 << (b & 7);
                active += 1;
            }
        }
        if active == 256 {
            return;
        }
        idx = end;
    }
}

/// Returns `true` iff every byte `b` in `bytes` has `lens[b] != 0`.
#[inline]
pub(crate) fn all_bytes_covered(bytes: &[u8], lens: &[u8; 256]) -> bool {
    let (seen_bits, active, s0) = build_seen_bits(lens);
    if active == 256 || bytes.is_empty() {
        return true;
    }
    if active == 1 {
        return all_bytes_eq(bytes, s0);
    }
    find_first_unseen(bytes, &seen_bits).is_none()
}

/// Packs `src[i] == target_sym` into LSB-first bitmap `bm_out[..src.len().div_ceil(8)]` (clearing
/// trailing bits past `src.len()`) and returns `k_right` (number of matching bytes).
#[inline]
pub(crate) fn pack_eq_bytes(src: &[u8], target_sym: u8, bm_out: &mut [u8]) -> usize {
    let len = src.len();
    let nbytes = len.div_ceil(8);
    assert!(bm_out.len() >= nbytes);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() && len >= 8 {
            // SAFETY: `cfg` guarantees NEON and `bm_out` holds `nbytes` writable bytes.
            return unsafe { neon::pack_eq_bytes_neon(src, target_sym, &mut bm_out[..nbytes]) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set and `bm_out` holds `nbytes` bytes.
            return unsafe {
                x86_512::pack_eq_bytes_avx512(src, target_sym, &mut bm_out[..nbytes])
            };
        }
        if len >= 32 && feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2` and `bm_out` holds `nbytes` bytes.
            return unsafe { x86::pack_eq_bytes_avx2(src, target_sym, &mut bm_out[..nbytes]) };
        }
    }
    bm_out[..nbytes].fill(0);
    let mut rc = 0usize;
    for (idx, &b) in src.iter().enumerate() {
        if b == target_sym {
            bm_out[idx >> 3] |= 1u8 << (idx & 7);
            rc += 1;
        }
    }
    rc
}

#[inline]
unsafe fn map_bytes_lut_scalar_raw<const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    dst_ptr: *mut u8,
) -> bool {
    let mut hit = 0u8;
    for (i, &s) in src.iter().enumerate() {
        let v = lut[usize::from(s)];
        if CHECK_FF {
            hit |= u8::from(v == 0xFF);
        }
        unsafe { *dst_ptr.add(i) = v };
    }
    CHECK_FF && hit != 0
}

#[inline]
fn map_bytes_lut_inner<const CHECK_FF: bool>(src: &[u8], lut: &[u8; 256], dst: &mut [u8]) -> bool {
    assert!(dst.len() >= src.len(), "LUT output buffer too short");
    unsafe { map_bytes_lut_raw::<CHECK_FF>(src, lut, dst.as_mut_ptr()) }
}

#[inline]
unsafe fn map_bytes_lut_raw<const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    dst_ptr: *mut u8,
) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() && src.len() >= 16 {
            // SAFETY: `cfg` guarantees NEON and caller guarantees `dst_ptr` holds `src.len()` bytes.
            return unsafe { neon::map_bytes_lut_neon::<CHECK_FF>(src, lut, dst_ptr) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set.
            let dst = unsafe { core::slice::from_raw_parts_mut(dst_ptr, src.len()) };
            return unsafe { x86_512::map_bytes_lut_avx512::<CHECK_FF>(src, lut, dst) };
        }
        if feats.avx2 && src.len() >= 64 {
            // SAFETY: Runtime CPUID verified `avx2` and `dst_ptr` holds `src.len()` bytes.
            let dst = unsafe { core::slice::from_raw_parts_mut(dst_ptr, src.len()) };
            return unsafe { x86::map_bytes_lut_avx2::<CHECK_FF>(src, lut, dst) };
        }
    }
    unsafe { map_bytes_lut_scalar_raw::<CHECK_FF>(src, lut, dst_ptr) }
}

/// Fused symbol-to-code LUT + flat bit-packer for root `Flat(d)` (`d in 2..=7`, `base_rank == 0`).
///
/// Appends `ceil(symbols.len() * d / 8)` packed bytes directly to `dst` without materializing a
/// separate `ranks_root` buffer, returning `Some(missing)` when handled (`missing == true` iff
/// `!has_all_256` and at least one symbol maps to `0xFF`). Returns `None` when no fused SIMD
/// kernel applies so the caller falls back to the two-pass path.
#[inline]
pub(crate) fn try_encode_flat_root(
    d: u8,
    symbols: &[u8],
    sym_to_rank: &[u8; 256],
    has_all_256: bool,
    dst: &mut Vec<u8>,
) -> Option<bool> {
    debug_assert!((2..=7).contains(&d));
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() && symbols.len() >= 32 {
            let len = symbols.len();
            let depth_usize = usize::from(d);
            let start_len = dst.len();
            let nbytes = (len * depth_usize).div_ceil(8);
            // Reserve 16 bytes past `nbytes` so 16-byte SIMD stores never touch unreserved memory.
            dst.reserve(nbytes + 16);
            // SAFETY: `dst` has at least `nbytes + 16` spare bytes, and `encode_flat_root_neon`
            // plus `pack_flat_mapped_tail_raw` initialize every byte in `0..nbytes`.
            let res = unsafe {
                let out_ptr = dst.as_mut_ptr().add(start_len);
                if has_all_256 {
                    neon::encode_flat_root_neon::<false>(
                        d,
                        symbols,
                        sym_to_rank,
                        out_ptr,
                        nbytes + 16,
                    )
                } else {
                    neon::encode_flat_root_neon::<true>(
                        d,
                        symbols,
                        sym_to_rank,
                        out_ptr,
                        nbytes + 16,
                    )
                }
            };
            let Ok(done) = res else {
                return Some(true);
            };
            if done < len {
                if !has_all_256
                    && symbols[done..]
                        .iter()
                        .any(|&s| sym_to_rank[usize::from(s)] == 0xFF)
                {
                    return Some(true);
                }
                // SAFETY: `done` is a multiple of 8 (`done * d` is byte-aligned) and
                // `dst[start_len..start_len + nbytes]` covers the remaining packed bytes.
                unsafe {
                    pack_flat_tail_raw(
                        d,
                        symbols,
                        done,
                        |sym| sym_to_rank[usize::from(sym)],
                        dst.as_mut_ptr().add(start_len),
                    );
                }
            }
            // SAFETY: Every byte in `start_len..start_len + nbytes` was initialized above.
            unsafe { dst.set_len(start_len + nbytes) };
            return Some(false);
        }
    }
    let _ = (d, symbols, sym_to_rank, has_all_256, dst);
    None
}

/// Packs `n` codes (`ranks[i] - base_rank`, each in `0..(1 << d)`) into `ceil(n * d / 8)` bytes
/// appended to `dst`.
#[inline]
pub(crate) fn pack_flat_codes(d: u8, ranks: &[u8], base_rank: u8, dst: &mut Vec<u8>) {
    assert!((2..=8).contains(&d), "invalid flat subtree depth {d}");
    debug_assert!(
        ranks
            .iter()
            .all(|&r| u16::from(r.wrapping_sub(base_rank)) < (1u16 << d)),
        "pack_flat_codes rank out of range for d={d}, base_rank={base_rank}"
    );
    let len = ranks.len();
    let depth_usize = usize::from(d);
    let start_len = dst.len();
    let nbytes = (len * depth_usize).div_ceil(8);
    if d == 8 && base_rank == 0 {
        dst.extend_from_slice(ranks);
        return;
    }
    // Reserve 16 bytes of store slack past `nbytes` so SIMD packers can write whole 16-byte vectors
    // without zero-filling `dst[start_len..start_len + nbytes]` up front.
    dst.reserve(nbytes + 16);
    // SAFETY: `dst` has at least `nbytes + 16` spare bytes after `start_len`.
    let out_ptr = unsafe { dst.as_mut_ptr().add(start_len) };

    #[cfg_attr(
        not(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_feature = "neon")
        )),
        expect(unused_mut, reason = "only SIMD paths advance `done`")
    )]
    let mut done = 0usize;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if len >= 16 {
            // SAFETY: `cfg` guarantees NEON and all SIMD stores stay within `nbytes + 16` bytes.
            done = unsafe { neon::pack_flat_codes_neon(d, ranks, base_rank, out_ptr, nbytes + 16) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if len >= 64 && feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set and `out_ptr` holds `nbytes` bytes.
            done = unsafe { x86_512::pack_flat_codes_avx512(d, ranks, base_rank, out_ptr) };
        }
        if done == 0 && len >= 32 && d <= 7 && feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2` and `out_ptr` holds `nbytes + 16` bytes.
            done = unsafe { x86::pack_flat_codes_avx2(d, ranks, base_rank, out_ptr, nbytes + 16) };
        }
    }
    if d == 8 {
        for (i, &r) in ranks[done..len].iter().enumerate() {
            // SAFETY: `done + i < len == nbytes`.
            unsafe { *out_ptr.add(done + i) = r.wrapping_sub(base_rank) };
        }
        // SAFETY: Every byte in `0..len == nbytes` was written above.
        unsafe { dst.set_len(start_len + nbytes) };
        return;
    }
    if done < len {
        // SAFETY: Every SIMD packer advances `done` by a multiple of 8 (`done * d` is byte-aligned)
        // and `out_ptr` has `nbytes` reserved bytes.
        unsafe {
            pack_flat_tail_raw(d, ranks, done, |rank| rank.wrapping_sub(base_rank), out_ptr);
        }
    }
    // SAFETY: Every byte in `start_len..start_len + nbytes` was initialized above.
    unsafe { dst.set_len(start_len + nbytes) };
}

#[inline]
unsafe fn pack_flat_tail_raw(
    depth: u8,
    src: &[u8],
    start: usize,
    map: impl Fn(u8) -> u8,
    out_ptr: *mut u8,
) {
    let len = src.len();
    let depth_usize = usize::from(depth);
    let bit_pos = start * depth_usize;
    debug_assert_eq!(bit_pos & 7, 0);
    let mut byte_idx = bit_pos >> 3;
    let mut bits = 0usize;
    let mut acc = 0u64;
    let code_mask = (1u64 << depth_usize) - 1;
    for &byte in &src[start..len] {
        let code = u64::from(map(byte)) & code_mask;
        acc |= code << bits;
        bits += depth_usize;
        while bits >= 8 {
            // SAFETY: Caller reserved `ceil(len * depth / 8)` bytes at `out_ptr`.
            unsafe { *out_ptr.add(byte_idx) = acc as u8 };
            acc >>= 8;
            bits -= 8;
            byte_idx += 1;
        }
    }
    if bits > 0 {
        // SAFETY: Final partial byte sits at `ceil(len * depth / 8) - 1`.
        unsafe { *out_ptr.add(byte_idx) = acc as u8 };
    }
}

/// Packs 64 `0/1` bytes (each byte must be strictly `0` or `1`) into one `u64` bitmask in `O(1)`
/// SIMD / SWAR instructions.
#[inline]
pub(crate) fn pack_64_bytes01(bytes01: &[u8]) -> u64 {
    let chunk64 = &bytes01[..64];
    debug_assert!(chunk64.iter().all(|&b| b <= 1));
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `cfg` guarantees NEON and `chunk64.len() == 64`.
        unsafe { neon::pack_64_bytes01_neon(chunk64) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86::features().avx2 {
            // SAFETY: Runtime CPUID verified `avx2` and `chunk64.len() == 64`.
            return unsafe { x86::pack_64_bytes01_avx2(chunk64) };
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    pack_64_bytes01_scalar(chunk64)
}

/// Packs each 64-byte chunk of `0/1` bytes as [`pack_64_bytes01`] does, xor-ed with `xor`, into
/// the matching little-endian word of `dst`, checking CPU features once for the whole run.
#[inline]
pub(crate) fn pack_bytes01_words(chunks: &[[u8; 64]], xor: u64, dst: &mut [[MaybeUninit<u8>; 8]]) {
    #[cfg(target_arch = "x86_64")]
    if x86::features().avx2 {
        // SAFETY: Runtime CPUID verified `avx2`.
        unsafe { x86::pack_bytes01_words_avx2(chunks, xor, dst) };
        return;
    }
    for (d, c) in dst.iter_mut().zip(chunks) {
        *d = (pack_64_bytes01(c) ^ xor)
            .to_le_bytes()
            .map(MaybeUninit::new);
    }
}

/// Portable scalar SWAR implementation of [`pack_64_bytes01`].
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
fn pack_64_bytes01_scalar(bytes01: &[u8]) -> u64 {
    let chunk64 = &bytes01[..64];
    debug_assert!(chunk64.iter().all(|&b| b <= 1));
    let mut out = 0u64;
    for blk in 0..8 {
        let base = blk * 8;
        let word = u64::from_le_bytes([
            chunk64[base],
            chunk64[base + 1],
            chunk64[base + 2],
            chunk64[base + 3],
            chunk64[base + 4],
            chunk64[base + 5],
            chunk64[base + 6],
            chunk64[base + 7],
        ]);
        // Each byte is `0` or `1`: bit `8*k` * `1 << (56 - 7*k)` lands at bit `56 + k`,
        // with strictly zero cross-lane carry into bits `56..64`.
        let byte_bits = ((word & 0x0101_0101_0101_0101).wrapping_mul(0x0102_0408_1020_4080)) >> 56;
        out |= byte_bits << (blk * 8);
    }
    out
}

#[cfg(all(test, target_arch = "aarch64", feature = "std"))]
std::thread_local! {
    /// Lets tests verify NEON slot-DP sweeps against the scalar fallback on `aarch64`.
    static DISABLE_NEON_FAST: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn neon_disabled_for_tests() -> bool {
    #[cfg(all(test, feature = "std"))]
    {
        DISABLE_NEON_FAST.with(core::cell::Cell::get)
    }
    #[cfg(not(all(test, feature = "std")))]
    {
        false
    }
}

/// Whether wide model rows can record packed item decisions on this CPU.
#[inline]
pub(crate) fn packed_dp_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let f = x86::features();
        f.avx2 && !f.avx512
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Runs the `solve_slot_dp` 0/1 row knapsack sweep with a target SIMD kernel when available,
/// returning `true` if handled.
#[expect(clippy::too_many_arguments)]
#[inline]
pub(crate) fn dp_sweep_row_simd(
    row: &mut [f32],
    prow: &mut [MaybeUninit<u16>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    a_coeff: &[f32],
    tc1: f32,
    dpt_parity: &[f32],
    dpt_stride: usize,
) -> bool {
    assert!(
        row.len() > jcap
            && prow.len() > jcap
            && a_coeff.len() > bmax
            && dpt_stride > jcap
            && bmax
                .checked_add(1)
                .and_then(|rows| rows.checked_mul(dpt_stride))
                .is_some_and(|need| dpt_parity.len() >= need),
        "dp_sweep_row_simd slice bounds mismatch"
    );
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() {
            let need_len = if jcap < 20 { 20 } else { 36 };
            if jcap < 36 && dpt_stride >= 36 && row.len() >= need_len && prow.len() >= need_len {
                // SAFETY: `cfg` guarantees NEON and slice bounds were asserted above.
                unsafe {
                    neon::dp_sweep_row_neon(
                        row, prow, jcap, border, bmax, a_coeff, tc1, dpt_parity, dpt_stride,
                    );
                }
            } else {
                // SAFETY: `cfg` guarantees NEON and slice bounds were asserted above.
                unsafe {
                    neon::dp_sweep_row_neon_general(
                        row, prow, jcap, border, bmax, a_coeff, tc1, dpt_parity, dpt_stride,
                    );
                }
            }
            return true;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified `AVX512F`+`BW`+`VL`; slice bounds were asserted above.
            unsafe {
                x86_512::dp_sweep_row_avx512(
                    row, prow, jcap, border, bmax, a_coeff, tc1, dpt_parity, dpt_stride,
                );
            }
            return true;
        }
        if feats.avx2 {
            // SAFETY: Runtime CPUID verified `AVX2`; slice bounds were asserted above.
            unsafe {
                x86::dp_sweep_row_avx2(
                    row, prow, jcap, border, bmax, a_coeff, tc1, dpt_parity, dpt_stride,
                );
            }
            return true;
        }
    }
    let _ = (
        row, prow, jcap, border, bmax, a_coeff, tc1, dpt_parity, dpt_stride,
    );
    false
}

/// Fixed model inputs shared by every packed DP row at a level.
pub(crate) struct PackedDpSweep<'a> {
    border: &'a [usize],
    bmax: usize,
    a_row: &'a [f32; 9],
    tc1: f32,
    dpt: [&'a [f32]; 2],
    stride: usize,
}

impl<'a> PackedDpSweep<'a> {
    pub(crate) fn new(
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
        #[cfg(target_arch = "x86_64")]
        if x86::features().avx2 {
            return Some(Self {
                border,
                bmax,
                a_row,
                tc1,
                dpt,
                stride,
            });
        }
        let _ = (border, bmax, a_row, tc1, dpt, stride);
        None
    }

    #[inline]
    pub(crate) fn apply(
        &self,
        parity: usize,
        row: &mut [f32],
        marks: &mut [MaybeUninit<u8>],
        jcap: usize,
    ) {
        assert!(parity < 2 && row.len() > jcap && self.stride > jcap);
        assert!(marks.len() >= 8 * (jcap + 1).div_ceil(8));
        debug_assert!(row[..=jcap].iter().all(|&x| x >= 0.0));
        #[cfg(target_arch = "x86_64")]
        // SAFETY: Construction verified AVX2 and immutable model bounds once.
        // The row, mark-plane and parity bounds are checked above for this call.
        unsafe {
            x86_dp::sweep_packed_avx2(
                self,
                parity,
                row.as_mut_ptr(),
                marks.as_mut_ptr().cast(),
                jcap,
            );
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (self.border, self.bmax, self.a_row, self.tc1, self.dpt);
    }
}

/// Test entry point for one parity plane; production shares a context across rows.
#[cfg(all(test, target_arch = "x86_64", feature = "std"))]
#[expect(clippy::too_many_arguments)]
pub(crate) fn dp_sweep_row_packed_simd(
    row: &mut [f32],
    marks: &mut [MaybeUninit<u8>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    a_row: &[f32; 9],
    tc1: f32,
    dpt: &[f32],
    stride: usize,
) -> bool {
    let Some(sweep) = PackedDpSweep::new(border, bmax, a_row, tc1, [dpt, dpt], stride) else {
        return false;
    };
    sweep.apply(0, row, marks, jcap);
    true
}

/// Reconstruct a row's chunk powers by undoing item decisions in reverse pass order.
pub(crate) fn dp_trace_packed(
    marks: &[u8],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    mut j: usize,
) -> u16 {
    assert!(j <= jcap);
    let width = (jcap + 1).div_ceil(8);
    assert!(marks.len() >= 8 * width);
    let pad = width * 8 - (jcap + 1);
    let mut picked = 0u16;
    for &b in border.iter().rev() {
        if b <= bmax {
            let step = 1usize << (b - 1);
            if j >= step && marks[(b - 1) * width + (pad + j) / 8] >> ((pad + j) & 7) & 1 != 0 {
                picked |= 1 << b;
                j -= step;
            }
        }
    }
    picked
}
/// Runs one destination row of the `solve_slot_dp` doubling transition with a SIMD kernel,
/// returning `false` without touching `cost` when none applies.
///
/// # Safety
///
/// Every source cell `cost[(t0 + jp2) * w + src_j]` read for `jp2 in jlo..=jhi2` (with
/// `k1 = 2 * jp2 + pp`, `t1 = t0 + jp2`, `src_j = (k1 - (t1 & 1)) >> 1` when `((t1 ^ k1) & 1) == 0`
/// and `src_j = (k1 - 1 - (t1 & 1)) >> 1` when `((t1 ^ k1) & 1) != 0 && k1 > 0`) must be
/// initialized.
#[expect(clippy::too_many_arguments)]
#[inline]
pub(crate) unsafe fn dp_double_row_simd(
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
    assert!(
        pp <= 1
            && jhi2 < w
            && nrow_off + jhi2 < cost.len()
            && (t0 + jhi2) * w + jhi2 < cost.len()
            && 2 * jhi2 + pp < dp0.len(),
        "dp_double_row_simd slice bounds mismatch"
    );
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() {
            // SAFETY: `cfg` guarantees NEON and slice bounds were asserted above.
            unsafe {
                neon::dp_double_row_neon(cost, w, nrow_off, jlo, jhi2, t0, pp, a0, tcz, dp0);
            }
            return true;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 && cost.len() < i32::MAX as usize {
            // SAFETY: Runtime CPUID verified `AVX512F`; `solve_slot_dp_inner` passes the bounds
            // its scalar loop reads, and `cost` indices fit `i32`.
            unsafe {
                x86_512::dp_double_row_avx512::<false>(
                    cost, w, nrow_off, jlo, jhi2, t0, pp, a0, tcz, dp0,
                );
            }
            return true;
        }
        if feats.avx2 && cost.len() < i32::MAX as usize {
            // SAFETY: Runtime CPUID verified `AVX2`; bounds match scalar and `cost` indices fit `i32`.
            unsafe {
                x86::dp_double_row_avx2(cost, w, nrow_off, jlo, jhi2, t0, pp, a0, tcz, dp0);
            }
            return true;
        }
    }
    let _ = (cost, w, nrow_off, jlo, jhi2, t0, pp, a0, tcz, dp0);
    false
}

/// Compact 16-byte per-symbol rANS encode slot for 4x4 NEON transpose + 32-bit reciprocal division.
#[cfg(any(target_arch = "aarch64", test))]
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub(crate) struct RansEncSlot16 {
    pub(crate) x_max: u32,
    pub(crate) mul32: u32,
    pub(crate) neg_sh: i32,
    pub(crate) freq_cum: u32,
}

/// Struct-of-arrays and 16B-aligned slot encode tables of one static byte-rANS model.
pub(crate) struct RansEncTables {
    #[cfg(target_arch = "x86_64")]
    pub(crate) x_max: [u32; 256],
    #[cfg(target_arch = "x86_64")]
    pub(crate) freq: [u32; 256],
    #[cfg(target_arch = "x86_64")]
    pub(crate) cumfreq: [u32; 256],
    #[cfg(target_arch = "x86_64")]
    pub(crate) recip: [u64; 256],
    /// Packed AVX2 encode slot: `mul32 | ((freq | (cumfreq << 12) | (shift << 23)) << 32)`.
    #[cfg(target_arch = "x86_64")]
    pub(crate) avx2_pack: [u64; 256],
    #[cfg(any(target_arch = "aarch64", test))]
    pub(crate) slots16: [RansEncSlot16; 256],
}

#[cfg(any(
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )
))]
#[inline]
fn run_rans_encode(
    bm_len: usize,
    emitted_rev: &mut Vec<u16>,
    encode: impl FnOnce(*mut u16) -> usize,
) -> bool {
    let n_stripes = bm_len.div_ceil(32);
    emitted_rev.reserve(n_stripes * 32 + 16);
    let base = emitted_rev.len();
    // SAFETY: `emitted_rev` has room for `n_stripes * 32 + 16` words after `base`, and `encode`
    // initializes `written` words.
    unsafe {
        let written = encode(emitted_rev.as_mut_ptr().add(base));
        emitted_rev.set_len(base + written);
    }
    true
}

/// Runs the 32-lane static byte-rANS encoder over `bm` with a SIMD kernel, pushing renormalization
/// words to `emitted_rev` in the exact same order as the scalar encoder. Returns `false` without
/// touching anything when no SIMD kernel applies.
#[inline]
pub(crate) fn encode_byte_rans_simd(
    bm: &[u8],
    flip: u8,
    tail_mask: u8,
    tables: &RansEncTables,
    states: &mut [u32; 32],
    emitted_rev: &mut Vec<u16>,
) -> bool {
    if bm.is_empty() {
        return false;
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        if !neon_disabled_for_tests() {
            return run_rans_encode(bm.len(), emitted_rev, |out| {
                // SAFETY: `aarch64` guarantees NEON, and `out` has room for 16-word overhang.
                unsafe {
                    neon::encode_byte_rans_neon(bm, flip, tail_mask, &tables.slots16, states, out)
                }
            });
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            return run_rans_encode(bm.len(), emitted_rev, |out| {
                // SAFETY: Runtime CPUID verified the AVX-512 set, and `out` has room for one word
                // per lane per stripe plus a 16-word store overhang.
                unsafe {
                    x86_512::encode_byte_rans_avx512(bm, flip, tail_mask, tables, states, out)
                }
            });
        }
        if feats.avx2 && feats.popcnt {
            return run_rans_encode(bm.len(), emitted_rev, |out| {
                // SAFETY: Runtime CPUID verified `AVX2`+`POPCNT`, and `out` has room for one word
                // per lane per stripe plus a 16-word store overhang.
                unsafe { x86::encode_byte_rans_avx2(bm, flip, tail_mask, tables, states, out) }
            });
        }
    }
    let _ = (bm, flip, tail_mask, tables, states, emitted_rev);
    false
}

/// Decodes a 32-lane static byte-rANS bitmap stream with SIMD when this CPU has a kernel for it.
/// Returns `None` without touching anything when it has none. Otherwise every byte of `out` is
/// written, `states` holds the final lane states and the result is the number of words read, or
/// an error when the stream runs out of renormalization words.
///
/// `table[slot]` packs `byte | bias << 8 | freq << 19` for each of the 2048 slots.
#[inline]
pub(crate) fn decode_byte_rans(
    states: &mut [u32; 32],
    table: &[u32; 2048],
    words: &[[u8; 2]],
    xor_mask: u8,
    rans_l: u32,
    out: &mut [MaybeUninit<u8>],
) -> Option<crate::error::Result<usize>> {
    let read: Option<Option<usize>> = 'simd: {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if !neon_disabled_for_tests() {
            // SAFETY: `aarch64` guarantees NEON; `out` holds `out.len()` bytes.
            break 'simd Some(unsafe {
                neon::decode_byte_rans_neon(
                    states,
                    table,
                    words,
                    xor_mask,
                    rans_l,
                    out.as_mut_ptr().cast(),
                    out.len(),
                )
            });
        }
        #[cfg(target_arch = "x86_64")]
        {
            let feats = x86::features();
            if feats.avx512 {
                // SAFETY: AVX-512 support was checked at runtime; `out` holds `out.len()` bytes.
                break 'simd Some(unsafe {
                    x86_512::decode_byte_rans_avx512(
                        states,
                        table,
                        words,
                        xor_mask,
                        rans_l,
                        out.as_mut_ptr().cast(),
                        out.len(),
                    )
                });
            }
            if feats.avx2 && feats.popcnt {
                // SAFETY: Runtime CPUID verified `avx2+popcnt`; `out` holds `out.len()` bytes.
                break 'simd Some(unsafe {
                    x86::decode_byte_rans_avx2(
                        states,
                        table,
                        words,
                        xor_mask,
                        rans_l,
                        out.as_mut_ptr().cast(),
                        out.len(),
                    )
                });
            }
        }
        let _ = (states, table, words, xor_mask, rans_l, out);
        None
    };
    read.map(|r| {
        r.ok_or_else(|| {
            crate::error::pivco_err!("Truncated PIVCO byte-rANS renormalization word stream")
        })
    })
}

/// Reverses `words_rev` (`u16` words) and writes them in little-endian byte order to `dst_bytes`.
///
/// # Safety
/// `dst_bytes` must be valid for `words_rev.len() * 2` byte writes.
#[inline]
pub(crate) unsafe fn reverse_copy_u16_le(words_rev: &[u16], dst_bytes: *mut u8) {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        if !neon_disabled_for_tests() {
            // SAFETY: `cfg` guarantees NEON on little-endian `aarch64`; caller upholds `dst_bytes`.
            unsafe { neon::reverse_copy_u16_le_neon(words_rev, dst_bytes) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if words_rev.len() >= 32 && feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set; caller upholds `dst_bytes`.
            unsafe { x86_512::reverse_copy_u16_le_avx512(words_rev, dst_bytes) };
            return;
        }
        if words_rev.len() >= 16 && feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2`; caller upholds `dst_bytes`.
            unsafe { x86::reverse_copy_u16_le_avx2(words_rev, dst_bytes) };
            return;
        }
    }
    for (idx, &word) in words_rev.iter().rev().enumerate() {
        let le = word.to_le_bytes();
        // SAFETY: `idx * 2 + 2 <= words_rev.len() * 2`.
        unsafe {
            *dst_bytes.add(idx * 2) = le[0];
            *dst_bytes.add(idx * 2 + 1) = le[1];
        }
    }
}

/// Counts `[w == 0, w == 1, w == 2, w == 3, w == 8]` where `w = (b ^ flip).count_ones()` across
/// `bytes` with SIMD when available, using zero stack memory.
#[inline]
pub(crate) fn count_pop01238_bytes(bytes: &[u8], flip: u8) -> [usize; 5] {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() && bytes.len() >= 16 {
            // SAFETY: `cfg` guarantees NEON.
            return unsafe { neon::count_pop01238_bytes_neon(bytes, flip) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512_hist {
            // SAFETY: Runtime CPUID verified `avx512f+bw+bitalg+bmi2+popcnt`.
            return unsafe { x86_512::count_pop01238_bytes_avx512(bytes, flip) };
        }
        if bytes.len() >= 32 && feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2`.
            return unsafe { x86::count_pop01238_bytes_avx2(bytes, flip) };
        }
    }
    count_pop01238_bytes_scalar(bytes, flip)
}

#[inline]
fn count_pop01238_bytes_scalar(bytes: &[u8], flip: u8) -> [usize; 5] {
    let mut totals = [0usize; 5];
    for &b in bytes {
        match POPCNT8[usize::from(b ^ flip)] {
            0 => totals[0] += 1,
            1 => totals[1] += 1,
            2 => totals[2] += 1,
            3 => totals[3] += 1,
            8 => totals[4] += 1,
            _ => {}
        }
    }
    totals
}

/// Whether the fused map/partition can replace a trusted root's separate map pass.
#[inline]
pub(crate) fn mapped_partition_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let f = x86::features();
        f.avx512 || (f.avx2 && f.popcnt)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Maps trusted symbols and partitions ranks; preserves the ordinary bitmap/rank streams.
#[expect(clippy::too_many_arguments)]
pub(crate) fn partition_mapped_root(
    symbols: &[u8],
    lut: &[u8; 256],
    max_sym: u8,
    pivot: u8,
    bm: &mut [u8],
    left: &mut [u8],
    right: &mut [u8],
    keep_left: bool,
    keep_right: bool,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        assert!(mapped_partition_available());
        assert!(bm.len() >= symbols.len().div_ceil(8));
        assert!(left.len() >= symbols.len() + 64 && right.len() >= symbols.len() + 64);
        macro_rules! run {
            ($l:literal, $r:literal) => {{
                // SAFETY: Runtime gate checks all required features, all outputs are bounded above,
                // and the caller uses the same trusted-symbol/max-symbol contract as bounded LUT map.
                unsafe {
                    if !x86::features().avx512 {
                        if max_sym < 16 {
                            x86::partition_mapped_avx2::<1, $l, $r>(
                                symbols, lut, pivot, bm, left, right,
                            )
                        } else if max_sym < 32 {
                            x86::partition_mapped_avx2::<2, $l, $r>(
                                symbols, lut, pivot, bm, left, right,
                            )
                        } else if max_sym < 64 {
                            x86::partition_mapped_avx2::<4, $l, $r>(
                                symbols, lut, pivot, bm, left, right,
                            )
                        } else if max_sym < 128 {
                            x86::partition_mapped_avx2::<8, $l, $r>(
                                symbols, lut, pivot, bm, left, right,
                            )
                        } else {
                            x86::partition_mapped_avx2::<16, $l, $r>(
                                symbols, lut, pivot, bm, left, right,
                            )
                        }
                    } else if max_sym < 64 {
                        x86_512::mapped_partition::<1, $l, $r>(
                            symbols, lut, pivot, bm, left, right,
                        )
                    } else if max_sym < 128 {
                        x86_512::mapped_partition::<2, $l, $r>(
                            symbols, lut, pivot, bm, left, right,
                        )
                    } else {
                        x86_512::mapped_partition::<4, $l, $r>(
                            symbols, lut, pivot, bm, left, right,
                        )
                    }
                }
            }};
        }
        match (keep_left, keep_right) {
            (true, true) => run!(true, true),
            (true, false) => run!(true, false),
            (false, true) => run!(false, true),
            (false, false) => run!(false, false),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (
            symbols, lut, max_sym, pivot, bm, left, right, keep_left, keep_right,
        );
        unreachable!("fused mapped partition requires x86 SIMD")
    }
}

/// Compacts an initialized PH body without an intermediate buffer. The forward SIMD
/// copies avoid the short-distance overlapping memmove path used by libc on x86.
pub(crate) fn shift_ph_body_left(buf: &mut [u8], src: usize, dst: usize) {
    assert!(dst <= src && src <= buf.len());
    #[cfg(target_arch = "x86_64")]
    {
        let n = buf.len() - src;
        let f = x86::features();
        let p = buf.as_mut_ptr();
        // SAFETY: The pointers share the unique slice's provenance; dst <= src and
        // src + n == buf.len() bound reads/writes. Dispatch checks target features.
        unsafe {
            if f.avx512 {
                x86_512::shift_ph_body_left(p.add(src), p.add(dst), n);
                return;
            }
            if f.avx2 {
                x86::shift_ph_body_left(p.add(src), p.add(dst), n);
                return;
            }
        }
    }
    buf.copy_within(src.., dst);
}

/// SIMD doubling for a triangular slot table. Sources must satisfy the same live-state
/// invariant as the rectangular transition; every row t has t/2+1 entries.
/// # Safety
/// Every source lane the scalar transition reads is initialized; destination/dp0 bounds
/// hold for jlo..=jhi2. Source rows are no higher than the destination row.
#[expect(clippy::too_many_arguments)]
pub(crate) unsafe fn dp_double_row_triangular_simd(
    cost: &mut [MaybeUninit<f32>],
    nrow_off: usize,
    jlo: usize,
    jhi2: usize,
    t0: usize,
    pp: usize,
    a0: f32,
    tcz: f32,
    dp0: &[f32],
) -> bool {
    assert!(nrow_off + jhi2 < cost.len() && 2 * jhi2 + pp < dp0.len());
    #[cfg(target_arch = "x86_64")]
    {
        let f = x86::features();
        // SAFETY: Runtime gate and the caller's initialized-state invariant cover the kernels.
        unsafe {
            if f.avx512 {
                x86_512::dp_double_row_avx512::<true>(
                    cost, 0, nrow_off, jlo, jhi2, t0, pp, a0, tcz, dp0,
                );
                return true;
            }
            if f.avx2 {
                x86::dp_double_row_triangular_avx2(cost, nrow_off, jlo, jhi2, t0, pp, a0, tcz, dp0);
                return true;
            }
        }
    }
    let _ = (cost, nrow_off, jlo, jhi2, t0, pp, a0, tcz, dp0);
    false
}

#[cfg(test)]
pub(crate) mod test_only {
    use alloc::vec::Vec;

    pub(crate) fn popcount_bits_scalar(bm: &[u8], bit_len: usize) -> usize {
        super::popcount_bits_scalar(bm, bit_len)
    }

    pub(crate) fn merge_vec_vec_scalar(
        bm: &[u8],
        k: usize,
        left: &[u8],
        right: &[u8],
        out: &mut [u8],
    ) -> usize {
        assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
        let out = &mut out[..k];
        // SAFETY: Disjoint slices; `bm` covers `k` bits, `out` has length `k`, and reads clamp to
        // `left.len()` and `right.len()`.
        unsafe {
            super::merge_vec_vec_tail_raw(
                bm,
                0,
                k,
                left.as_ptr(),
                0,
                left.len(),
                right.as_ptr(),
                0,
                right.len(),
                out.as_mut_ptr(),
            )
        }
    }

    pub(crate) fn merge_cst_vec_scalar(
        bm: &[u8],
        k: usize,
        cst0: u8,
        vec_right: &[u8],
        out: &mut [u8],
    ) -> usize {
        assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
        let out = &mut out[..k];
        // SAFETY: Disjoint slices; `bm` covers `k` bits, `out` has length `k`, and reads clamp to
        // `vec_right.len()`.
        unsafe {
            super::merge_cst_side_tail_raw::<false>(
                bm,
                0,
                k,
                cst0,
                vec_right.as_ptr(),
                0,
                vec_right.len(),
                out.as_mut_ptr(),
            )
        }
    }

    pub(crate) fn merge_vec_cst_scalar(
        bm: &[u8],
        k: usize,
        vec_left: &[u8],
        cst1: u8,
        out: &mut [u8],
    ) -> usize {
        assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
        let out = &mut out[..k];
        // SAFETY: Disjoint slices; `bm` covers `k` bits, `out` has length `k`, and reads clamp to
        // `vec_left.len()`.
        unsafe {
            super::merge_cst_side_tail_raw::<true>(
                bm,
                0,
                k,
                cst1,
                vec_left.as_ptr(),
                0,
                vec_left.len(),
                out.as_mut_ptr(),
            )
        }
    }

    pub(crate) fn merge_cst_cst_scalar(bm: &[u8], k: usize, cst0: u8, cst1: u8, out: &mut [u8]) {
        super::merge_cst_cst_scalar(bm, k, cst0, cst1, out);
    }

    pub(crate) fn unpack_flat_wide_scalar(
        d: u8,
        n: usize,
        packed: &[u8],
        c2s: &[u8; 256],
        out: &mut [u8],
    ) {
        super::unpack_flat_wide_scalar(d, n, packed, c2s, out);
    }

    pub(crate) fn unpack_flat_codes_scalar(
        d: u8,
        n: usize,
        packed: &[u8],
        c2s: &[u8; 64],
        out: &mut [u8],
    ) {
        super::unpack_flat_codes_scalar(d, n, packed, c2s, out);
    }

    pub(crate) fn partition_ranks_by_pivot(
        ranks: &[u8],
        pivot_rank: u8,
        bm_out: &mut [u8],
        left_out: &mut [u8],
        right_out: &mut [u8],
    ) -> usize {
        super::partition_ranks_for_children(
            ranks, pivot_rank, bm_out, left_out, right_out, true, true,
        )
    }

    pub(crate) fn partition_ranks_scalar(
        ranks: &[u8],
        pivot_rank: u8,
        bm_out: &mut [u8],
        left_out: &mut [u8],
        right_out: &mut [u8],
    ) -> usize {
        super::partition_ranks_sides_scalar::<true, true>(
            ranks, pivot_rank, bm_out, left_out, right_out,
        )
    }

    pub(crate) fn map_bytes_lut_scalar(input: &[u8], lut: &[u8; 256], out: &mut [u8]) -> bool {
        assert!(out.len() >= input.len(), "LUT output buffer too short");
        // SAFETY: `out` has at least `input.len()` writable bytes.
        unsafe { super::map_bytes_lut_scalar_raw::<true>(input, lut, out.as_mut_ptr()) }
    }

    pub(crate) fn pack_flat_codes_scalar(d: u8, ranks: &[u8], base_rank: u8, dst: &mut Vec<u8>) {
        assert!((2..=8).contains(&d), "invalid flat subtree depth {d}");
        let depth_usize = usize::from(d);
        let start_len = dst.len();
        let nbytes = (ranks.len() * depth_usize).div_ceil(8);
        dst.resize(start_len + nbytes, 0);
        // SAFETY: `dst[start_len..]` has `nbytes` initialized bytes.
        unsafe {
            super::pack_flat_tail_raw(
                d,
                ranks,
                0,
                |rank| rank.wrapping_sub(base_rank),
                dst.as_mut_ptr().add(start_len),
            );
        }
    }

    pub(crate) fn pack_64_bytes01_scalar(bytes01: &[u8]) -> u64 {
        super::pack_64_bytes01_scalar(bytes01)
    }

    pub(crate) fn count_pop01238_bytes_scalar(bytes: &[u8], flip: u8) -> [usize; 5] {
        super::count_pop01238_bytes_scalar(bytes, flip)
    }

    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    pub(crate) fn has_avx512() -> bool {
        super::x86::features().avx512
    }

    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    pub(crate) fn has_avx2() -> bool {
        super::x86::features().avx2
    }

    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    pub(crate) fn set_avx512_disabled(disabled: bool) {
        super::x86::DISABLE_AVX512.with(|cell| cell.set(disabled));
    }

    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    pub(crate) fn set_avx2_disabled(disabled: bool) {
        super::x86::DISABLE_AVX2.with(|cell| cell.set(disabled));
    }

    #[cfg(all(target_arch = "aarch64", feature = "std"))]
    pub(crate) fn set_neon_disabled(disabled: bool) {
        super::DISABLE_NEON_FAST.with(|cell| cell.set(disabled));
    }
}
