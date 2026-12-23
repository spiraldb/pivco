// SPDX-License-Identifier: Apache-2.0
//! Optional CUDA execution for Pivco byte streams.

#[cfg(all(test, feature = "cuda"))]
#[test]
fn launch_on_device() {
    unsafe extern "C" {
        fn pivco_cuda_probe() -> i32;
    }
    // SAFETY: the probe takes no inputs and waits for its own kernel.
    assert_eq!(unsafe { pivco_cuda_probe() }, 0);
}
