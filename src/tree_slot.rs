// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Exact alphabetic coding as aligned power-of-two intervals in `2^limit` slots.
//!
//! A leaf of depth `limit-k` occupies `2^k` slots, beginning at a multiple of that width.
//! Ordered intervals tiling the entire capacity are exactly the valid alphabetic prefix
//! trees. Relative to one slot per leaf, such a leaf consumes `2^k-1` extra slots and saves
//! `k*weight` bits. Maximize those savings with state (leaves consumed, extra slots consumed).
//! The caller bounds capacity relative to the alphabet size, keeping the state and trace small.
//! Its cost-width bound also ensures that accumulated savings plus the reachable-state
//! marker fit in W. Costs are exact; a strict comparison keeps earlier choices on ties.
use super::{DpWeight, MAX_SYMBOLS, MAX_TREE_DEPTH};
use alloc::vec;

pub(super) fn depths<W: DpWeight>(active: &[(u8, u64)], limit: u8) -> Option<[u8; MAX_SYMBOLS]> {
    let n = active.len();
    if n < 2 || limit == 0 || limit > MAX_TREE_DEPTH || n > 1usize << limit {
        return None;
    }
    let deficit = (1usize << limit) - n;
    let states = deficit + 1;
    let max_k = (states.ilog2() as usize).min(usize::from(limit) - 1);
    let mut previous = vec![W::ZERO; states];
    let mut current = vec![W::ZERO; states];
    let mut trace = vec![0u8; n * states];
    previous[0] = W::from_u64(1);
    for (i, &(_, raw_weight)) in active.iter().enumerate() {
        current.copy_from_slice(&previous);
        let weight = W::from_u64(raw_weight.max(1));
        let mut saving = W::ZERO;
        for k in 1..=max_k {
            saving = saving.add(weight);
            let width = 1usize << k;
            let delta = width - 1;
            let first = (width - (i & (width - 1))) & (width - 1);
            for d in (first..states - delta).step_by(width) {
                if previous[d] == W::ZERO {
                    continue;
                }
                let candidate = previous[d].slot_add(saving);
                if candidate > current[d + delta] {
                    current[d + delta] = candidate;
                    trace[i * states + d + delta] = k as u8;
                }
            }
        }
        core::mem::swap(&mut previous, &mut current);
    }
    if previous[deficit] == W::ZERO {
        return None;
    }
    let mut result = [0u8; MAX_SYMBOLS];
    let mut d = deficit;
    for i in (0..n).rev() {
        let k = trace[i * states + d];
        result[i] = limit - k;
        d -= (1usize << k) - 1;
    }
    assert_eq!(d, 0);
    Some(result)
}

#[cfg(target_arch = "x86_64")]
fn depths_with<W: DpWeight>(
    active: &[(u8, u64)],
    limit: u8,
    mut update: impl FnMut(&[W], &mut [W], &mut [u8], usize, W, u8) -> usize,
) -> Option<[u8; MAX_SYMBOLS]> {
    let n = active.len();
    if n < 2 || limit == 0 || limit > MAX_TREE_DEPTH || n > 1usize << limit {
        return None;
    }
    let deficit = (1usize << limit) - n;
    let states = deficit + 1;
    let max_k = (states.ilog2() as usize).min(usize::from(limit) - 1);
    let mut previous = vec![W::ZERO; states];
    let mut current = vec![W::ZERO; states];
    let mut trace = vec![0u8; n * states];
    previous[0] = W::from_u64(1);
    for (i, &(_, raw_weight)) in active.iter().enumerate() {
        current.copy_from_slice(&previous);
        let weight = W::from_u64(raw_weight.max(1));
        let mut saving = W::ZERO;
        for k in 1..=max_k {
            saving = saving.add(weight);
            let width = 1usize << k;
            let delta = width - 1;
            let first = (width - (i & (width - 1))) & (width - 1);
            let first = update(
                &previous,
                &mut current,
                &mut trace[i * states..(i + 1) * states],
                first,
                saving,
                k as u8,
            );
            for d in (first..states - delta).step_by(width) {
                if previous[d] == W::ZERO {
                    continue;
                }
                let candidate = previous[d].slot_add(saving);
                if candidate > current[d + delta] {
                    current[d + delta] = candidate;
                    trace[i * states + d + delta] = k as u8;
                }
            }
        }
        core::mem::swap(&mut previous, &mut current);
    }
    if previous[deficit] == W::ZERO {
        return None;
    }
    let mut result = [0u8; MAX_SYMBOLS];
    let mut d = deficit;
    for i in (0..n).rev() {
        let k = trace[i * states + d];
        result[i] = limit - k;
        d -= (1usize << k) - 1;
    }
    assert_eq!(d, 0);
    Some(result)
}

#[cfg(target_arch = "x86_64")]
pub(super) fn depths_u32(active: &[(u8, u64)], limit: u8) -> Option<[u8; MAX_SYMBOLS]> {
    // The tight-capacity solver already visits few states. Keep its scalar code shape.
    if limit > MAX_TREE_DEPTH || (1usize << limit) <= 2 * active.len() {
        return depths::<u32>(active, limit);
    }
    let features = crate::simd::x86::features();
    if features.avx512_base {
        return depths_with(
            active,
            limit,
            |previous, current, trace, first, saving, k| {
                if k <= 3 {
                    // SAFETY: Runtime CPUID verified F/BW/VL; k is in 1..=3. The initialized
                    // cost and trace slices have equal lengths and the cost bound fits u32.
                    unsafe { update_avx512(previous, current, trace, first, saving, k) }
                } else {
                    first
                }
            },
        );
    }
    if features.avx2 {
        return depths_with(
            active,
            limit,
            |previous, current, trace, first, saving, k| {
                if k == 1 {
                    // SAFETY: Runtime CPUID verified AVX2. All slices have equal lengths
                    // and initialized elements; every candidate cost fits u32.
                    unsafe { update_avx2(previous, current, trace, first, saving) }
                } else {
                    first
                }
            },
        );
    }
    depths::<u32>(active, limit)
}

/// Returns the first unprocessed, width-aligned source state.
///
/// # Safety
/// F/BW/VL are available, 1<=k<=3, and all initialized slices have equal lengths.
/// Every reachable state plus saving fits u32; first is aligned to the candidate width.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn update_avx512(
    previous: &[u32],
    current: &mut [u32],
    trace: &mut [u8],
    mut first: usize,
    saving: u32,
    k: u8,
) -> usize {
    use core::arch::x86_64::{
        _mm_mask_storeu_epi8, _mm_set1_epi8, _mm512_add_epi32, _mm512_cmp_epu32_mask,
        _mm512_loadu_si512, _mm512_mask_storeu_epi32, _mm512_set1_epi32, _mm512_setzero_si512,
    };
    let width = 1usize << k;
    let delta = width - 1;
    let end = previous.len() - delta;
    let pattern = match k {
        1 => 0x5555,
        2 => 0x1111,
        3 => 0x0101,
        _ => unreachable!(),
    };
    // SAFETY: first+16<=end and end+delta==length keep all loads/stores within
    // their initialized slices. The constant lane pattern preserves dyadic alignment.
    unsafe {
        let saving = _mm512_set1_epi32(saving as i32);
        let zero = _mm512_setzero_si512();
        let choice = _mm_set1_epi8(k as i8);
        while first + 16 <= end {
            let old = _mm512_loadu_si512(previous.as_ptr().add(first).cast());
            let candidate = _mm512_add_epi32(old, saving);
            let best = _mm512_loadu_si512(current.as_ptr().add(first + delta).cast());
            let mask = pattern
                & _mm512_cmp_epu32_mask::<4>(old, zero)
                & _mm512_cmp_epu32_mask::<6>(candidate, best);
            _mm512_mask_storeu_epi32(
                current.as_mut_ptr().add(first + delta).cast(),
                mask,
                candidate,
            );
            _mm_mask_storeu_epi8(trace.as_mut_ptr().add(first + delta).cast(), mask, choice);
            first += 16;
        }
    }
    first
}

/// Returns the first unprocessed, width-2 source state.
///
/// # Safety
/// AVX2 is available and all initialized slices have equal lengths. Every reachable
/// state plus saving fits u32; first is aligned to the width-2 candidate interval.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn update_avx2(
    previous: &[u32],
    current: &mut [u32],
    trace: &mut [u8],
    mut first: usize,
    saving: u32,
) -> usize {
    use core::arch::x86_64::{
        _mm_blendv_epi8, _mm_loadl_epi64, _mm_set1_epi8, _mm_storel_epi64, _mm256_add_epi32,
        _mm256_and_si256, _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_cmpgt_epi32,
        _mm256_loadu_si256, _mm256_maskstore_epi32, _mm256_movemask_ps, _mm256_set1_epi32,
        _mm256_setr_epi32, _mm256_setzero_si256, _mm256_xor_si256,
    };
    let end = previous.len() - 1;
    // SAFETY: first+8<=end and end+1==length keep all loads/stores within their
    // initialized slices. movemask is 0..=255, within the full eight-byte mask table.
    unsafe {
        let saving = _mm256_set1_epi32(saving as i32);
        let zero = _mm256_setzero_si256();
        let sign = _mm256_set1_epi32(i32::MIN);
        let pattern = _mm256_setr_epi32(-1, 0, -1, 0, -1, 0, -1, 0);
        let choice = _mm_set1_epi8(1);
        while first + 8 <= end {
            let old = _mm256_loadu_si256(previous.as_ptr().add(first).cast());
            let candidate = _mm256_add_epi32(old, saving);
            let best = _mm256_loadu_si256(current.as_ptr().add(first + 1).cast());
            let reachable = _mm256_xor_si256(_mm256_cmpeq_epi32(old, zero), _mm256_set1_epi32(-1));
            let better = _mm256_cmpgt_epi32(
                _mm256_xor_si256(candidate, sign),
                _mm256_xor_si256(best, sign),
            );
            let mask = _mm256_and_si256(pattern, _mm256_and_si256(reachable, better));
            _mm256_maskstore_epi32(current.as_mut_ptr().add(first + 1).cast(), mask, candidate);
            let bits = _mm256_movemask_ps(_mm256_castsi256_ps(mask)) as usize;
            let bytes = _mm_loadl_epi64(crate::simd::MERGE_BITS_TAB.0[bits].as_ptr().cast());
            let old_trace = _mm_loadl_epi64(trace.as_ptr().add(first + 1).cast());
            _mm_storel_epi64(
                trace.as_mut_ptr().add(first + 1).cast(),
                _mm_blendv_epi8(old_trace, choice, bytes),
            );
            first += 8;
        }
    }
    first
}

#[cfg(test)]
mod tests {
    use super::depths;
    use alloc::vec;
    use alloc::vec::Vec;
    fn reference(weights: &[u64], limit: u8) -> u128 {
        let n = weights.len();
        let inf = u128::MAX / 4;
        let mut previous = vec![inf; n * n];
        for i in 0..n {
            previous[i * n + i] = 0;
        }
        for _ in 0..limit {
            let mut next = vec![inf; n * n];
            for i in 0..n {
                next[i * n + i] = 0;
            }
            for span in 1..n {
                for i in 0..n - span {
                    let j = i + span;
                    let sum: u128 = weights[i..=j].iter().map(|&x| u128::from(x)).sum();
                    for k in i..j {
                        next[i * n + j] = next[i * n + j]
                            .min(sum + previous[i * n + k] + previous[(k + 1) * n + j]);
                    }
                }
            }
            previous = next;
        }
        previous[n - 1]
    }
    #[test]
    fn exact_against_cubic_and_dyadic_order() {
        let mut seed = 0x7895_31A5_3F17_u64;
        for n in [2usize, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
            let minimum = n.next_power_of_two().trailing_zeros() as u8;
            for limit in [minimum, (minimum + 1).min(11), 11] {
                for pattern in 0..30 {
                    let weights: Vec<_> = (0..n)
                        .map(|i| {
                            seed ^= seed << 13;
                            seed ^= seed >> 7;
                            seed ^= seed << 17;
                            match pattern {
                                0 => 1,
                                1 => 1 << i.min(20),
                                2 => 1 << (n - i - 1).min(20),
                                3 => {
                                    if i == n / 2 {
                                        1_000_000
                                    } else {
                                        1
                                    }
                                }
                                _ => 1 + seed % 1000,
                            }
                        })
                        .collect();
                    let active: Vec<_> = weights
                        .iter()
                        .enumerate()
                        .map(|(i, &w)| (i as u8, w))
                        .collect();
                    let result = depths::<u64>(&active, limit).expect("valid depths");
                    if weights.iter().sum::<u64>() <= u64::from(u32::MAX / 512) {
                        assert_eq!(result, depths::<u32>(&active, limit).unwrap());
                        #[cfg(all(target_arch = "x86_64", feature = "std"))]
                        {
                            use crate::simd::{KernelCap, set_kernel_cap};
                            for cap in [KernelCap::Native, KernelCap::V4, KernelCap::NoAvx512] {
                                set_kernel_cap(cap);
                                assert_eq!(result, super::depths_u32(&active, limit).unwrap());
                            }
                            set_kernel_cap(KernelCap::Native);
                        }
                        #[cfg(all(target_arch = "x86_64", not(feature = "std")))]
                        assert_eq!(result, super::depths_u32(&active, limit).unwrap());
                    }
                    let huge: Vec<_> = active
                        .iter()
                        .map(|&(sym, w)| (sym, w.saturating_mul(1 << 50)))
                        .collect();
                    let wide = depths::<u128>(&huge, limit).unwrap();
                    let huge_weights: Vec<_> = huge.iter().map(|&(_, w)| w).collect();
                    let huge_cost: u128 = huge_weights
                        .iter()
                        .zip(wide)
                        .map(|(&w, d)| u128::from(w) * u128::from(d))
                        .sum();
                    assert_eq!(huge_cost, reference(&huge_weights, limit));
                    let mut position = 0usize;
                    for &d in &result[..n] {
                        assert!((1..=limit).contains(&d));
                        let width = 1usize << (limit - d);
                        assert_eq!(position % width, 0);
                        position += width;
                    }
                    assert_eq!(position, 1usize << limit);
                    let got: u128 = weights
                        .iter()
                        .zip(result)
                        .map(|(&w, d)| u128::from(w) * u128::from(d))
                        .sum();
                    assert_eq!(
                        got,
                        reference(&weights, limit),
                        "n={n} limit={limit} pattern={pattern}"
                    );
                }
            }
        }
    }
    #[test]
    fn wide_constructor_dispatch_matches_cubic_cost() {
        use crate::{PivcoTree, PivcoTreeMode};
        for (n, limit) in [(128usize, 10u8), (129, 9), (239, 11)] {
            for width in 0..3 {
                let weights: Vec<u64> = (0..n)
                    .map(|i| match width {
                        0 => 1u64 << i.min(12),
                        1 => (1u64 << i.min(12)) * 1_000_000_000,
                        _ => u64::MAX >> (12 - i.min(12)),
                    })
                    .collect();
                let expected = reference(&weights, limit);
                let mut counts = [0u64; 256];
                counts[..n].copy_from_slice(&weights);
                let check = || {
                    let tree = PivcoTree::from_histogram_with_max_depth(
                        &counts,
                        PivcoTreeMode::OrderPreserving,
                        true,
                        limit,
                    )
                    .expect("valid bounded histogram");
                    let lens = tree.code_lens();
                    let cost: u128 = weights
                        .iter()
                        .zip(lens)
                        .map(|(&w, d)| u128::from(w) * u128::from(d))
                        .sum();
                    assert_eq!(cost, expected, "n={n} limit={limit} width={width}");
                    assert!(tree.is_order_preserving());
                    assert!(lens[..n].iter().all(|&d| d > 0 && d <= limit));
                    let kraft: usize = lens[..n].iter().map(|&d| 1usize << (limit - d)).sum();
                    assert_eq!(kraft, 1usize << limit);
                    assert_eq!(
                        PivcoTree::from_bytes(&tree.to_bytes()).unwrap().code_lens(),
                        lens
                    );
                };
                #[cfg(all(target_arch = "x86_64", feature = "std"))]
                {
                    use crate::simd::{KernelCap, set_kernel_cap};
                    for cap in [KernelCap::Native, KernelCap::V4, KernelCap::NoAvx512] {
                        set_kernel_cap(cap);
                        check();
                    }
                    set_kernel_cap(KernelCap::Native);
                }
                #[cfg(not(all(target_arch = "x86_64", feature = "std")))]
                check();
            }
        }
    }
}
