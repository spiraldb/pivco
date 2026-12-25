// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use pivco_cuda as _; // Link the crate's native library.

unsafe extern "C" {
    fn pivco_cuda_copy(
        input: *const u32,
        output: *mut u32,
        vectors: u32,
        repeats: u32,
        ms: *mut f32,
    ) -> i32;
}

/// Verify the graph's final output and return elapsed milliseconds for all copies.
pub fn time_copy(vectors: u32, repeats: u32) -> f32 {
    let words = vectors.checked_mul(4).unwrap();
    let input: Vec<u32> = (0..words).collect();
    let mut output = vec![0; input.len()];
    let mut ms = 0.;
    // SAFETY: Each vector spans four u32s in both live buffers. The call waits
    // for transfers and does not retain the buffers or the elapsed-time pointer.
    let status = unsafe {
        pivco_cuda_copy(
            input.as_ptr(),
            output.as_mut_ptr(),
            vectors,
            repeats,
            &mut ms,
        )
    };
    assert_eq!(status, 0, "CUDA copy failed with status {status}");
    assert!(input == output, "CUDA graph copied incorrect bytes");
    ms
}
