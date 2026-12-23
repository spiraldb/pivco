// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

/// Produces the two existing binary bitmaps of a three-symbol leaf chain.
///
/// # Safety
/// The target features are available. `out` has at least twice `src.len().div_ceil(8)`
/// bytes, is disjoint from `src`, and every source symbol belongs to the supplied tree.
#[target_feature(enable = "avx2,bmi2,popcnt")]
pub(crate) unsafe fn encode_spine_bits_fast<const ROOT_RIGHT: bool>(
    src: &[u8],
    leaves: [u8; 2],
    out: &mut [u8],
    stride: usize,
) -> (usize, usize) {
    use core::arch::x86_64::{
        _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_set1_epi8, _pext_u64,
    };
    let root = _mm256_set1_epi8(leaves[0] as i8);
    let child = _mm256_set1_epi8(leaves[1] as i8);
    let mut child_len = 0usize;
    let mut child_ones = 0usize;
    let mut pending = 0u64;
    let mut used = 0usize;
    let mut emitted = 0usize;
    let mut at = 0usize;
    macro_rules! chunk {
        ($p:expr,$live:expr,$full:expr,$count:expr) => {{
            let p = $p;
            // SAFETY: the caller supplies a full source chunk, or a zero-padded local tail.
            let a = unsafe { _mm256_loadu_si256(p.cast()) };
            let b = unsafe { _mm256_loadu_si256(p.add(32).cast()) };
            let root_eq = (u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, root)) as u32)
                | (u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi8(b, root)) as u32) << 32))
                & $live;
            let root_bits = if ROOT_RIGHT { root_eq } else { $live ^ root_eq };
            if $full {
                // SAFETY: one complete source chunk produces eight in-bounds bitmap bytes.
                unsafe {
                    out.as_mut_ptr()
                        .add(at / 8)
                        .cast::<u64>()
                        .write_unaligned(root_bits.to_le());
                }
            } else {
                let bytes = root_bits.to_le_bytes();
                out[at / 8..at / 8 + $count.div_ceil(8)]
                    .copy_from_slice(&bytes[..$count.div_ceil(8)]);
            }
            let selected = $live ^ root_eq;
            if selected != 0 {
                let eq = (u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, child)) as u32)
                    | (u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi8(b, child)) as u32) << 32))
                    & selected;
                let bits = _pext_u64(eq, selected);
                let n = selected.count_ones() as usize;
                child_len += n;
                child_ones += eq.count_ones() as usize;
                // `used` is below 64 before appending a chunk. Only a full-word
                // flush needs the high carry, so keep the frequent path in one GPR.
                let prior_used = used;
                pending |= bits.wrapping_shl(prior_used as u32);
                used += n;
                if used >= 64 {
                    // SAFETY: emitted child bits never exceed consumed source positions, so
                    // this complete word fits in the second bitmap's `stride` bytes.
                    unsafe {
                        out.as_mut_ptr()
                            .add(stride + emitted)
                            .cast::<u64>()
                            .write_unaligned(pending.to_le());
                    }
                    pending = if prior_used == 0 {
                        0
                    } else {
                        bits >> (64 - prior_used)
                    };
                    used -= 64;
                    emitted += 8;
                }
            }
        }};
    }
    while at + 64 <= src.len() {
        // SAFETY: `at + 64 <= src.len()`.
        chunk!(unsafe { src.as_ptr().add(at) }, u64::MAX, true, 64usize);
        at += 64;
    }
    if at < src.len() {
        let count = src.len() - at;
        let mut tail = [0u8; 64];
        tail[..count].copy_from_slice(&src[at..]);
        chunk!(tail.as_ptr(), u64::MAX >> (64 - count), false, count);
    }
    let bytes = pending.to_le_bytes();
    let n = used.div_ceil(8);
    let off = stride + emitted;
    out[off..off + n].copy_from_slice(&bytes[..n]);
    (child_len, child_ones)
}

/// Whether the CPU has `BMI2` and runs `PEXT` at full speed. `arch::level` caches the answer.
#[cold]
#[inline(never)]
pub(super) fn detect_fast_pext() -> bool {
    use core::arch::x86_64::__cpuid_count;
    use core::arch::x86_64::CpuidResult;

    // Miri has no `CPUID`; it runs the features the build enables.
    if cfg!(miri) {
        return cfg!(target_feature = "bmi2");
    }
    // A compile-time vector baseline can select a SIMD level even where runtime
    // feature detection is disabled. Keep the shuffle fallback on those targets.
    if cfg!(any(
        target_env = "sgx",
        target_os = "none",
        target_os = "uefi"
    )) {
        return false;
    }

    // `__cpuid_count` is safe from Rust 1.94 on, but unsafe at the crate's MSRV.
    let cpuid: unsafe fn(u32, u32) -> CpuidResult = __cpuid_count;
    // SAFETY: The guard above excludes environments without CPUID. Leaf 0 determines whether
    // leaf 7's BMI2 bit is meaningful before querying leaf 7.
    let (root, leaf1) = unsafe { (cpuid(0, 0), cpuid(1, 0)) };
    if root.eax < 7 {
        return false;
    }
    // SAFETY: `root.eax >= 7` guarantees leaf 7 is supported.
    let leaf7 = unsafe { cpuid(7, 0) };
    leaf7.ebx & (1 << 8) != 0 && pdep_cpu_policy([root.ebx, root.edx, root.ecx], leaf1.eax)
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

#[cfg(test)]
mod tests {
    use super::pdep_cpu_policy;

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
}
