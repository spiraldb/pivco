// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Merge kernel sets for the block walk, chosen once per block.
//!
//! A kernel set is a zero-sized token. [`Dispatch`] checks the CPU on every call, like the free
//! merge functions. The x86 tokens can only be made once the CPU is known to have their features,
//! so their kernels call the matching SIMD code directly. When the build enables those features
//! (`-C target-feature` or `-C target-cpu`), the token needs no CPU check: see
//! [`x86::STATIC_AVX512`].

#[cfg(target_arch = "x86_64")]
use super::x86;
#[cfg(target_arch = "x86_64")]
use super::x86_512;

/// The merge kernels the block walk calls.
///
/// The raw methods are the safety boundary: each has the contract of the free function it is
/// named after, and the provided methods check bounds before calling them.
pub(crate) trait MergeKernels: Copy {
    /// As [`super::merge_cst_side_raw`].
    ///
    /// # Safety
    ///
    /// As [`super::merge_cst_side_raw`].
    #[expect(clippy::too_many_arguments)]
    unsafe fn cst_side_raw<const INVERT: bool>(
        self,
        bm: &[u8],
        k: usize,
        cst_sym: u8,
        v_base: *const u8,
        v_len: usize,
        vector_count: usize,
        out_ptr: *mut u8,
    ) -> usize;

    /// As [`super::merge_vec_vec_raw`].
    ///
    /// # Safety
    ///
    /// As [`super::merge_vec_vec_raw`].
    #[expect(clippy::too_many_arguments)]
    unsafe fn vec_vec_raw(
        self,
        bm: &[u8],
        k: usize,
        l_base: *const u8,
        l_len: usize,
        r_base: *const u8,
        r_len: usize,
        out_ptr: *mut u8,
    ) -> usize;

    /// [`Self::cst_cst`] without its bounds checks.
    ///
    /// # Safety
    ///
    /// `bm` covers `k` bits and `out.len() == k`.
    unsafe fn cst_cst_raw(self, bm: &[u8], k: usize, cst0: u8, cst1: u8, out: &mut [u8]);

    /// As [`super::merge_cst_cst`].
    #[inline]
    fn cst_cst(self, bm: &[u8], k: usize, cst0: u8, cst1: u8, out: &mut [u8]) {
        assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
        let out = &mut out[..k];
        // SAFETY: checked just above.
        unsafe { self.cst_cst_raw(bm, k, cst0, cst1, out) }
    }

    /// As [`super::merge_cst_vec_in_place`].
    #[inline]
    fn cst_vec_in_place(
        self,
        bm: &[u8],
        k: usize,
        cst0: u8,
        k_left: usize,
        buf: &mut [u8],
    ) -> usize {
        super::merge_cst_side_in_place::<false, Self>(self, bm, k, cst0, k_left, buf)
    }

    /// As [`super::merge_vec_cst_in_place`].
    #[inline]
    fn vec_cst_in_place(
        self,
        bm: &[u8],
        k: usize,
        k_right: usize,
        cst1: u8,
        buf: &mut [u8],
    ) -> usize {
        super::merge_cst_side_in_place::<true, Self>(self, bm, k, cst1, k_right, buf)
    }

    /// As [`super::merge_vec_vec_in_place_left`].
    #[inline]
    fn vec_vec_in_place_left(
        self,
        bm: &[u8],
        k: usize,
        k_right: usize,
        right: &[u8],
        buf: &mut [u8],
    ) -> usize {
        assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
        assert!(buf.len() >= k, "in-place left buffer too short for k={k}");
        let buf_len = buf.len();
        let out_ptr = buf.as_mut_ptr();
        let l_off = k_right.min(buf_len);
        let l_len = buf_len - l_off;
        // SAFETY: `l_off <= buf_len`, `out_ptr` is valid for `k <= buf_len` writes, `l_base`
        // shares `out_ptr`'s provenance over `buf` with `l_len` readable bytes, and the kernel
        // clamps reads to `l_len` and `right.len()`.
        unsafe {
            let l_base = out_ptr.add(l_off).cast_const();
            self.vec_vec_raw(bm, k, l_base, l_len, right.as_ptr(), right.len(), out_ptr)
        }
    }

    /// As [`super::merge_vec_vec_in_place_right`].
    #[inline]
    fn vec_vec_in_place_right(
        self,
        bm: &[u8],
        k: usize,
        left: &[u8],
        k_left: usize,
        buf: &mut [u8],
    ) -> usize {
        assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
        assert!(buf.len() >= k, "in-place right buffer too short for k={k}");
        let buf_len = buf.len();
        let out_ptr = buf.as_mut_ptr();
        let r_off = k_left.min(buf_len);
        let r_len = buf_len - r_off;
        // SAFETY: `r_off <= buf_len`, `out_ptr` is valid for `k <= buf_len` writes, `r_base`
        // shares `out_ptr`'s provenance over `buf` with `r_len` readable bytes, and the kernel
        // clamps reads to `left.len()` and `r_len`.
        unsafe {
            let r_base = out_ptr.add(r_off).cast_const();
            self.vec_vec_raw(bm, k, left.as_ptr(), left.len(), r_base, r_len, out_ptr)
        }
    }
}

/// Checks the CPU on every call. The only set on targets without x86 tokens, and the fallback
/// on x86 CPUs without AVX2.
#[derive(Clone, Copy)]
pub(crate) struct Dispatch;

impl MergeKernels for Dispatch {
    #[inline]
    unsafe fn cst_side_raw<const INVERT: bool>(
        self,
        bm: &[u8],
        k: usize,
        cst_sym: u8,
        v_base: *const u8,
        v_len: usize,
        vector_count: usize,
        out_ptr: *mut u8,
    ) -> usize {
        // SAFETY: the caller's contract is this function's.
        unsafe {
            super::merge_cst_side_raw::<INVERT>(
                bm,
                k,
                cst_sym,
                v_base,
                v_len,
                vector_count,
                out_ptr,
            )
        }
    }

    #[inline]
    unsafe fn vec_vec_raw(
        self,
        bm: &[u8],
        k: usize,
        l_base: *const u8,
        l_len: usize,
        r_base: *const u8,
        r_len: usize,
        out_ptr: *mut u8,
    ) -> usize {
        // SAFETY: the caller's contract is this function's.
        unsafe { super::merge_vec_vec_raw(bm, k, l_base, l_len, r_base, r_len, out_ptr) }
    }

    #[inline]
    unsafe fn cst_cst_raw(self, bm: &[u8], k: usize, cst0: u8, cst1: u8, out: &mut [u8]) {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            // SAFETY: `cfg` guarantees NEON; `bm` covers all `k` bits and `out.len() == k`.
            unsafe { super::neon::merge_cst_cst_neon(bm, k, cst0, cst1, out) };
        }
        #[cfg(target_arch = "x86_64")]
        {
            let feats = x86::features();
            if feats.avx512 {
                // SAFETY: Runtime CPUID verified the AVX-512 set; `bm` covers `k` bits and
                // `out.len() == k`.
                unsafe { x86_512::merge_cst_cst_avx512(bm, k, cst0, cst1, out.as_mut_ptr()) };
                return;
            }
            if feats.avx2 {
                // SAFETY: Runtime CPUID verified `avx2`; `bm` covers `k` bits and `out.len() == k`.
                unsafe { x86::merge_cst_cst_avx2(bm, k, cst0, cst1, out) };
                return;
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        super::merge_cst_cst_scalar(bm, k, cst0, cst1, out);
    }
}

/// The `x86_512` kernels: proof that the CPU has every feature of
/// [`x86::X86Features::avx512`].
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct Avx512(());

#[cfg(target_arch = "x86_64")]
impl Avx512 {
    /// The token, if the CPU has the AVX-512 set. Always the token, with no CPU check, when the
    /// build enables the set.
    #[inline]
    pub(crate) fn detect() -> Option<Self> {
        (x86::STATIC_AVX512 || x86::features().avx512).then_some(Self(()))
    }
}

#[cfg(target_arch = "x86_64")]
impl MergeKernels for Avx512 {
    #[inline]
    unsafe fn cst_side_raw<const INVERT: bool>(
        self,
        bm: &[u8],
        k: usize,
        cst_sym: u8,
        v_base: *const u8,
        v_len: usize,
        _vector_count: usize,
        out_ptr: *mut u8,
    ) -> usize {
        // SAFETY: the token proves the AVX-512 set; the caller upholds the bounds.
        unsafe { x86_512::merge_cst_side_avx512::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr) }
    }

    #[inline]
    unsafe fn vec_vec_raw(
        self,
        bm: &[u8],
        k: usize,
        l_base: *const u8,
        l_len: usize,
        r_base: *const u8,
        r_len: usize,
        out_ptr: *mut u8,
    ) -> usize {
        // SAFETY: the token proves the AVX-512 set; the caller upholds the bounds.
        unsafe { x86_512::merge_vec_vec_avx512(bm, k, l_base, l_len, r_base, r_len, out_ptr) }
    }

    #[inline]
    unsafe fn cst_cst_raw(self, bm: &[u8], k: usize, cst0: u8, cst1: u8, out: &mut [u8]) {
        // SAFETY: the token proves the AVX-512 set; `bm` covers `k` bits and `out.len() == k`.
        unsafe { x86_512::merge_cst_cst_avx512(bm, k, cst0, cst1, out.as_mut_ptr()) }
    }
}

/// The `x86` kernels: proof that the CPU has `AVX2` and `POPCNT`. Short merges still take the
/// scalar paths, as under [`Dispatch`].
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct Avx2(());

#[cfg(target_arch = "x86_64")]
impl Avx2 {
    /// The token, if the CPU has `AVX2` and `POPCNT`. Always the token, with no CPU check, when
    /// the build enables both.
    #[inline]
    pub(crate) fn detect() -> Option<Self> {
        let has = x86::STATIC_AVX2 || {
            let feats = x86::features();
            feats.avx2 && feats.popcnt
        };
        has.then_some(Self(()))
    }
}

#[cfg(target_arch = "x86_64")]
impl MergeKernels for Avx2 {
    #[inline]
    unsafe fn cst_side_raw<const INVERT: bool>(
        self,
        bm: &[u8],
        k: usize,
        cst_sym: u8,
        v_base: *const u8,
        v_len: usize,
        vector_count: usize,
        out_ptr: *mut u8,
    ) -> usize {
        if v_len >= 16 || k >= 64 {
            // SAFETY: the token proves `avx2+popcnt`; the caller upholds the bounds.
            return unsafe {
                // As in `merge_cst_side_raw`: the branch per bitmap word pays off only at very
                // low density.
                if vector_count.saturating_mul(64) < k && k >= 256 {
                    x86::merge_cst_side_sparse_avx2::<INVERT>(
                        bm, k, cst_sym, v_base, v_len, out_ptr,
                    )
                } else {
                    x86::merge_cst_side_avx2::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr)
                }
            };
        }
        // SAFETY: the caller upholds the bounds; reads from `v_base` are clamped to `v_len`.
        unsafe {
            super::merge_cst_side_tail_raw::<INVERT>(bm, 0, k, cst_sym, v_base, 0, v_len, out_ptr)
        }
    }

    #[inline]
    unsafe fn vec_vec_raw(
        self,
        bm: &[u8],
        k: usize,
        l_base: *const u8,
        l_len: usize,
        r_base: *const u8,
        r_len: usize,
        out_ptr: *mut u8,
    ) -> usize {
        if l_len >= 16 && r_len >= 16 {
            // SAFETY: the token proves `avx2+popcnt`; the caller upholds the bounds.
            return unsafe {
                x86::merge_vec_vec_avx2(bm, k, l_base, l_len, r_base, r_len, out_ptr)
            };
        }
        // SAFETY: the caller upholds the bounds; reads are clamped to `l_len` and `r_len`.
        unsafe {
            super::merge_vec_vec_tail_raw(bm, 0, k, l_base, 0, l_len, r_base, 0, r_len, out_ptr)
        }
    }

    #[inline]
    unsafe fn cst_cst_raw(self, bm: &[u8], k: usize, cst0: u8, cst1: u8, out: &mut [u8]) {
        // SAFETY: the token proves `avx2`; `bm` covers `k` bits and `out.len() == k`.
        unsafe { x86::merge_cst_cst_avx2(bm, k, cst0, cst1, out) }
    }
}

/// Runs `$body` once with `$k` bound to the best merge kernel set for this CPU.
///
/// `$body` is expanded once per kernel set. A set the build enables is chosen with no CPU check,
/// and the walks for the sets after it are never called, so they are not kept in the binary.
#[cfg(target_arch = "x86_64")]
macro_rules! with_merge_kernels {
    ($k:ident => $body:expr) => {{
        if let Some($k) = $crate::simd::kernels::Avx512::detect() {
            $body
        } else if let Some($k) = $crate::simd::kernels::Avx2::detect() {
            $body
        } else {
            let $k = $crate::simd::kernels::Dispatch;
            $body
        }
    }};
}

/// Runs `$body` with `$k` bound to the merge kernel set for this target.
#[cfg(not(target_arch = "x86_64"))]
macro_rules! with_merge_kernels {
    ($k:ident => $body:expr) => {{
        let $k = $crate::simd::kernels::Dispatch;
        $body
    }};
}

pub(crate) use with_merge_kernels;
