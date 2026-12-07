// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Runtime-dispatched SVE rANS gathers and SVE2 histogram updates. Four active word lanes
//! interoperate with NEON and work at every supported SVE vector length.

use core::arch::aarch64::uint32x4_t;

/// # Safety
/// All four indices address readable `u32`s in `base`; the CPU supports SVE.
#[expect(clippy::inline_always)]
#[inline(always)]
pub(super) unsafe fn gather4(indices: uint32x4_t, base: *const u32) -> uint32x4_t {
    let values;
    unsafe {
        core::arch::asm!(
            "ptrue p0.s, vl4",
            "ld1w {{z0.s}}, p0/z, [{base}, z0.s, uxtw #2]",
            base = in(reg) base,
            inout("v0") indices => values,
            out("p0") _,
            options(nostack, readonly, preserves_flags),
        );
    }
    values
}

/// SVE2 histogram over four independent stripes. `HISTCNT` supplies prefix counts of duplicate
/// keys; the last active scatter lane for each address stores the full updated count.
/// The caller guarantees SVE2 and sufficient headroom in the `u32` bins.
///
/// Ordered scatter semantics: Arm SVE Programming Examples, ARM-DAI-0548, section A6.5.
#[target_feature(enable = "sve2")]
pub(super) unsafe fn histogram_4stripe(bytes: &[u8], h: &mut [[u32; 272]; 4]) {
    let n = bytes.len() & !15;
    if n != 0 {
        unsafe {
            core::arch::asm!(
                "ptrue p0.s, vl4",
                "2:",
                "ld1b {{z0.s}}, p0/z, [{src}]",
                "add {tmp}, {src}, #4",
                "ld1b {{z1.s}}, p0/z, [{tmp}]",
                "add {tmp}, {src}, #8",
                "ld1b {{z2.s}}, p0/z, [{tmp}]",
                "add {tmp}, {src}, #12",
                "ld1b {{z3.s}}, p0/z, [{tmp}]",
                "ld1w {{z4.s}}, p0/z, [{h0}, z0.s, uxtw #2]",
                "ld1w {{z5.s}}, p0/z, [{h1}, z1.s, uxtw #2]",
                "ld1w {{z6.s}}, p0/z, [{h2}, z2.s, uxtw #2]",
                "ld1w {{z7.s}}, p0/z, [{h3}, z3.s, uxtw #2]",
                "histcnt z16.s, p0/z, z0.s, z0.s",
                "histcnt z17.s, p0/z, z1.s, z1.s",
                "histcnt z18.s, p0/z, z2.s, z2.s",
                "histcnt z19.s, p0/z, z3.s, z3.s",
                "add z4.s, z4.s, z16.s",
                "add z5.s, z5.s, z17.s",
                "add z6.s, z6.s, z18.s",
                "add z7.s, z7.s, z19.s",
                "st1w {{z4.s}}, p0, [{h0}, z0.s, uxtw #2]",
                "st1w {{z5.s}}, p0, [{h1}, z1.s, uxtw #2]",
                "st1w {{z6.s}}, p0, [{h2}, z2.s, uxtw #2]",
                "st1w {{z7.s}}, p0, [{h3}, z3.s, uxtw #2]",
                "add {src}, {src}, #16",
                "subs {len}, {len}, #16",
                "b.ne 2b",
                src = inout(reg) bytes.as_ptr() => _,
                len = inout(reg) n => _,
                h0 = in(reg) h[0].as_mut_ptr(), h1 = in(reg) h[1].as_mut_ptr(),
                h2 = in(reg) h[2].as_mut_ptr(), h3 = in(reg) h[3].as_mut_ptr(),
                tmp = out(reg) _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("p0") _, options(nostack),
            );
        }
    }
    for &b in &bytes[n..] {
        h[0][usize::from(b)] += 1;
    }
}
