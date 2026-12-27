// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Joined libdispatch work for staging and readback.
use core::ffi::c_void;

const CHUNK: usize = if cfg!(miri) { 64 } else { 1 << 20 };
const THRESHOLD: usize = 4 * CHUNK;

#[cfg(not(miri))]
unsafe extern "C" {
    fn dispatch_apply_f(
        iterations: usize,
        queue: *mut c_void,
        context: *mut c_void,
        work: unsafe extern "C" fn(*mut c_void, usize),
    );
}

enum Job<'a, F> {
    Prepare(Option<F>),
    Copy(&'a mut [u8], &'a [u8]),
}

unsafe extern "C" fn execute<F: FnOnce()>(context: *mut c_void, index: usize) {
    // SAFETY: each invocation owns exactly one index of the job slice.
    // The slice and everything borrowed by its jobs live until dispatch joins.
    let job = unsafe { &mut *context.cast::<Job<'_, F>>().add(index) };
    match job {
        Job::Prepare(f) => f.take().unwrap()(),
        Job::Copy(dst, src) => dst.copy_from_slice(src),
    }
}

fn dispatch<F: FnOnce() + Send>(jobs: &mut [Job<'_, F>]) {
    let context = jobs.as_mut_ptr().cast();
    #[cfg(miri)]
    for i in 0..jobs.len() {
        // SAFETY: emulate the same callback with each index once.
        unsafe { execute::<F>(context, i) };
    }
    #[cfg(not(miri))]
    // SAFETY: dispatch_apply_f supplies each in-bounds index once and
    // joins before returning. The null queue selects DISPATCH_APPLY_AUTO.
    unsafe {
        dispatch_apply_f(jobs.len(), core::ptr::null_mut(), context, execute::<F>);
    }
}

pub(super) fn copy(dst: &mut [u8], spans: &[&[u8]]) {
    copy_with(dst, spans, || ());
}

// The scheduler needs only metadata, so it can run while the other
// workers stage the payload. Give it the first slot to start it early.
pub(super) fn copy_with<T: Send>(
    mut dst: &mut [u8],
    spans: &[&[u8]],
    prepare: impl FnOnce() -> T + Send,
) -> T {
    let large = dst.len() >= THRESHOLD;
    let mut jobs = alloc::vec::Vec::new();
    let mut result = None;
    if large {
        jobs.push(Job::Prepare(Some(|| result = Some(prepare()))));
    } else {
        result = Some(prepare());
    }
    for &src in spans {
        let (part, rest) = dst.split_at_mut(src.len());
        dst = rest;
        if large && src.len() >= CHUNK / 32 {
            jobs.extend(
                part.chunks_mut(CHUNK)
                    .zip(src.chunks(CHUNK))
                    .map(|(d, s)| Job::Copy(d, s)),
            );
        } else {
            part.copy_from_slice(src);
        }
    }
    assert!(dst.is_empty());
    if large {
        dispatch(&mut jobs);
    }
    drop(jobs);
    result.unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_spans_and_readback_miri() {
        let data: alloc::vec::Vec<_> = (0..THRESHOLD + 17).map(|i| (i % 251) as u8).collect();
        for n in [0, 1, THRESHOLD - 1, THRESHOLD, data.len()] {
            let src = &data[..n];
            let mut dst = alloc::vec![255; n + 2];
            let (a, b) = src.split_at(n / 3);
            for spans in [&[a, &[], b][..], &[src]] {
                dst.fill(255);
                let mut calls = 0;
                let prepared = copy_with(&mut dst[1..=n], spans, || {
                    calls += 1;
                    n
                });
                assert_eq!((prepared, calls), (n, 1));
                assert_eq!(&dst[1..=n], src);
                dst.fill(255);
                copy(&mut dst[1..=n], spans);
                assert_eq!(&dst[1..=n], src);
                assert_eq!((dst[0], dst[n + 1]), (255, 255));
            }
        }
    }
}
