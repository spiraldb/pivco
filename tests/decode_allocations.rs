// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Count allocations on the calling thread only, including the first rANS decode.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use pivco::{ByteDecoder, BytePredicate, BytesView, DecodeWorkspace, Result};

struct CountingAllocator;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: All allocations and frees use System with the original layout.
// The counter is a const-initialized thread local without a destructor.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get().wrapping_add(1)));
        // SAFETY: The caller provided a valid nonzero layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: The matching allocation was delegated to System.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn counted<T>(expected: usize, f: impl FnOnce() -> T) -> T {
    ALLOCATIONS.set(0);
    let result = f();
    assert_eq!(ALLOCATIONS.get(), expected);
    result
}

#[cfg(test)]
#[test]
fn first_decode_uses_one_preallocated_workspace_miri() -> Result<()> {
    let mut ws = counted(1, DecodeWorkspace::default);
    assert_eq!(ws.allocated_bytes(), 68_096);
    for wire in [
        include_bytes!("golden/v1/rans_tables_flip0.pvco").as_slice(),
        include_bytes!("golden/v1/rans_tables_flip1.pvco"),
        include_bytes!("golden/v1/segment_trees_forced.pvco"),
        include_bytes!("golden/v1/segment_trees_natural.pvco"),
        include_bytes!("golden/v1/depth11_flats_256.pvco"),
        include_bytes!("golden/v1/block_32768.pvco"),
        include_bytes!("golden/v1/raw_mixed.pvco"),
    ] {
        let mut out = vec![0; pivco::decompressed_len(wire)?];
        let mut decoder = counted(1, || ByteDecoder::for_container(wire))?;
        let n = counted(0, || decoder.decompress_into(wire, &mut out))?;
        assert_eq!(n, out.len());
        let mut trees = Vec::new();
        let view = BytesView::parse(wire, &mut trees)?;
        let mut dst = vec![0; n];
        counted(0, || view.decode_into_with_workspace(&mut ws, &mut dst))?;
        assert_eq!(dst, out);
        let mut mask = vec![0; n.div_ceil(8)];
        counted(0, || {
            view.evaluate_predicate_into(BytePredicate::Eq(out[0]), &mut ws, &mut mask)
        })?;
        for (i, &v) in out.iter().enumerate() {
            assert_eq!((mask[i / 8] >> (i % 8)) & 1, u8::from(v == out[0]));
        }
        counted(0, || view.decode_range_into(1, n, &mut decoder, &mut dst))?;
        assert_eq!(dst[..n - 1], out[1..]);
        counted(0, || decoder.decompress_into(wire, &mut dst))?;
        assert_eq!(dst, out);
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn segment_count_does_not_grow_the_workspace() -> Result<()> {
    // Size the decoder for just one tree, then reuse it for the largest tree directory.
    let single = pivco::compress_bytes(b"aaaa", pivco::ByteOptions::ph())?;
    let mut decoder = counted(1, || ByteDecoder::for_container(&single))?;
    for extra in [256u16, 257, u16::MAX] {
        let mut wire = pivco::ContainerHeader {
            version: pivco::FormatVersion::V1,
            features: pivco::FormatFeatures::SEGMENT_TREES,
            block_size: 32_768,
            len: 4,
            tree_len: 2,
        }
        .to_bytes()?
        .to_vec();
        wire.extend_from_slice(&[0, 0]);
        wire.extend_from_slice(&extra.to_le_bytes());
        for t in 1..=extra {
            wire.extend_from_slice(&[2, 0, 0, t as u8]);
        }
        wire.extend_from_slice(&extra.to_le_bytes());
        wire.resize(wire.len().next_multiple_of(4) + 16, 0);
        let mut out = [0; 4];
        counted(0, || decoder.decompress_into(&wire, &mut out))?;
        assert_eq!(out, [extra as u8; 4]);
    }
    Ok(())
}
