// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
//! Optional scoped-thread byte APIs, adapted from PR112 while retaining current planning and decoding.

use super::{
    BLOCK_OFFSET_MASK, ByteEncoder, ByteOptions, ContainerHeader, ContainerView, EncodedBytes,
    InlineSpanBuf, RAW_BLOCK_BIT, STACK_BM_BYTES, STACK_FAST_BLOCK_SIZE, STACK_SYM_BYTES,
    compress_bytes_into, decompress_bytes_into, decompress_raw_container,
    fit_trees_with_histograms, payload_capacity, planning_histogram, serial_planning_histograms,
};
use crate::bitmap_rans::{BmArena, LazyZeroBuf};
use crate::codec::{DecodeWorkspace, PlanOp, decode_block_with_slices};
use crate::error::{Result, pivco_ensure, pivco_err};
use crate::format::FormatFeatures;
use crate::tree::{MAX_SYMBOLS, MAX_TREE_NODES, PivcoTree};
use core::mem::MaybeUninit;

// Resolve public API links without importing names unused by this module's implementation.
#[cfg(doc)]
use super::{ByteDecoder, compress_bytes, decompress_bytes};

fn parallel_histograms(
    input: &[u8],
    opts: ByteOptions,
    seg_len: usize,
    threads: usize,
) -> Result<Vec<[u64; MAX_SYMBOLS]>> {
    let num_segs = input.len().div_ceil(seg_len);
    if threads <= 1 || num_segs < 8 {
        return serial_planning_histograms(input, opts, seg_len, threads);
    }
    let workers = threads.min(64).min(num_segs / 2);
    let per_worker = num_segs.div_ceil(workers);
    let mut hists = vec![[0; MAX_SYMBOLS]; num_segs];
    std::thread::scope(|scope| {
        let fill = |start: usize, dst: &mut [[u64; MAX_SYMBOLS]]| {
            for (i, counts) in dst.iter_mut().enumerate() {
                let lo = (start + i) * seg_len;
                let hi = (lo + seg_len).min(input.len());
                *counts = planning_histogram(
                    &input[lo..hi],
                    opts.sample_histogram,
                    opts.histogram_sampling,
                );
            }
        };
        let (first, rest) = hists.split_at_mut(per_worker);
        let mut handles = Vec::with_capacity(workers - 1);
        let mut failed = false;
        for (i, dst) in rest.chunks_mut(per_worker).enumerate() {
            match std::thread::Builder::new()
                .spawn_scoped(scope, move || fill((i + 1) * per_worker, dst))
            {
                Ok(handle) => handles.push(handle),
                Err(_) => failed = true,
            }
        }
        fill(0, first);
        for handle in handles {
            if handle.join().is_err() {
                failed = true;
            }
        }
        pivco_ensure!(!failed, "Pivco parallel histogram worker failed");
        Ok(())
    })?;
    Ok(hists)
}

/// Compresses `input` into a self-contained PIVCO-Huffman buffer across up to `threads`
/// threads using [`std::thread::scope`].
///
/// Produces a byte-for-byte identical container to [`compress_bytes`] that decodes with the
/// standard [`decompress_bytes`] / [`ByteDecoder`]. Falls back to single-threaded encoding when
/// `threads <= 1` or `input` spans fewer than 8 blocks.
#[cfg(feature = "std")]
pub fn compress_bytes_parallel(input: &[u8], opts: ByteOptions, threads: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    compress_bytes_parallel_into(input, opts, threads, &mut out)?;
    Ok(out)
}

/// Compresses `input` into a self-contained PIVCO-Huffman buffer appended to `out` across up to
/// `threads` threads using [`std::thread::scope`].
///
/// Produces a byte-for-byte identical container to [`compress_bytes_into`].
#[cfg(feature = "std")]
pub fn compress_bytes_parallel_into(
    input: &[u8],
    opts: ByteOptions,
    threads: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let block_size = opts.resolved_block_size()?;
    let max_depth = opts.resolved_max_depth()?;
    let len = input.len();
    let num_blocks = len.div_ceil(block_size);
    let num_workers = threads.min(64).min(num_blocks / 4).max(1);
    if num_workers <= 1 {
        return compress_bytes_into(input, opts, out);
    }
    let mut plan = fit_trees_with_histograms(
        input,
        opts,
        block_size,
        max_depth,
        threads,
        parallel_histograms,
    )?;
    plan.compact_raw_tree(num_blocks);
    let block_size = plan.adapt_block_size(len, block_size, opts);
    let num_blocks = len.div_ceil(block_size);
    let num_workers = threads.min(64).min(num_blocks / 4).max(1);
    let num_offsets = num_blocks + 1;
    let block_size_u16 =
        u16::try_from(block_size).map_err(|_| pivco_err!("Pivco block_size exceeds u16::MAX"))?;
    let blocks_per_worker = num_blocks.div_ceil(num_workers);

    let chunks_out: Vec<Result<(Vec<u32>, Vec<u8>)>> =
        std::thread::scope(|s| {
            enum WorkerTask<'a> {
                Spawned(std::thread::ScopedJoinHandle<'a, Result<(Vec<u32>, Vec<u8>)>>),
                Inline(Result<(Vec<u32>, Vec<u8>)>),
            }
            let mut tasks = Vec::with_capacity(num_workers.saturating_sub(1));
            for w in 1..num_workers {
                let b_start = w * blocks_per_worker;
                let b_end = ((w + 1) * blocks_per_worker).min(num_blocks);
                if b_start >= b_end {
                    break;
                }
                let plan_ref = &plan;
                match std::thread::Builder::new().spawn_scoped(s, move || {
                    encode_block_range(input, block_size, b_start, b_end, opts.pha_enabled, |b| {
                        (plan_ref.tree_of(b), true, plan_ref.block_force_raw(b))
                    })
                }) {
                    Ok(h) => tasks.push(WorkerTask::Spawned(h)),
                    Err(_) => tasks.push(WorkerTask::Inline(encode_block_range(
                        input,
                        block_size,
                        b_start,
                        b_end,
                        opts.pha_enabled,
                        |b| (plan_ref.tree_of(b), true, plan_ref.block_force_raw(b)),
                    ))),
                }
            }
            let b_end0 = blocks_per_worker.min(num_blocks);
            let first = encode_block_range(input, block_size, 0, b_end0, opts.pha_enabled, |b| {
                (plan.tree_of(b), true, plan.block_force_raw(b))
            });
            let mut results = Vec::with_capacity(tasks.len() + 1);
            results.push(first);
            for task in tasks {
                match task {
                    WorkerTask::Spawned(h) => results.push(h.join().unwrap_or_else(|_| {
                        Err(pivco_err!("Pivco parallel encoder worker panicked"))
                    })),
                    WorkerTask::Inline(r) => results.push(r),
                }
            }
            results
        });

    let mut total_payload = 0usize;
    let mut parts = Vec::with_capacity(chunks_out.len());
    for res in chunks_out {
        let (entries, payload) = res?;
        total_payload = total_payload
            .checked_add(payload.len())
            .ok_or_else(|| pivco_err!("Pivco payload size overflow"))?;
        parts.push((entries, payload));
    }
    pivco_ensure!(
        total_payload <= BLOCK_OFFSET_MASK as usize,
        "Pivco byte payload exceeds 2 GiB offset limit"
    );

    out.reserve(
        ContainerHeader::BYTES
            + 512 * plan.trees.len()
            + plan.block_trees.len()
            + 4 * num_offsets
            + total_payload,
    );
    let header_start = out.len();
    out.resize(header_start + ContainerHeader::BYTES, 0);
    let tree_start = out.len();
    plan.trees[0].write_to(out);
    let write_res: Result<()> = (|| {
        let tree_len = u16::try_from(out.len() - tree_start)
            .map_err(|_| pivco_err!("PivcoTree metadata exceeds u16::MAX"))?;
        plan.write_section_to(out)?;
        let header = ContainerHeader {
            features: plan.features(),
            block_size: block_size_u16,
            len: len as u64,
            tree_len,
        };
        out[header_start..header_start + ContainerHeader::BYTES]
            .copy_from_slice(&header.to_bytes()?);
        Ok(())
    })();
    if let Err(err) = write_res {
        out.truncate(header_start);
        return Err(err);
    }

    let offsets_pad = (4 - ((out.len() - header_start) & 3)) & 3;
    out.resize(out.len() + offsets_pad, 0);
    let offsets_start = out.len();
    out.resize(offsets_start + 4 * num_offsets, 0);
    let mut cursor = 0u32;
    let mut block_idx = 0usize;
    for (entries, payload) in &parts {
        for &entry in entries {
            let rel = entry & BLOCK_OFFSET_MASK;
            let raw = entry & RAW_BLOCK_BIT;
            let abs = cursor + rel;
            let p = offsets_start + 4 * (block_idx + 1);
            out[p..p + 4].copy_from_slice(&(abs | raw).to_le_bytes());
            block_idx += 1;
        }
        cursor += payload.len() as u32;
        out.extend_from_slice(payload);
    }
    Ok(())
}

/// Compresses `input` with a pre-built `tree` across up to `threads` threads using
/// [`std::thread::scope`], appending a self-contained container to `out`.
///
/// Produces a byte-for-byte identical container to [`EncodedBytes::encode_with_tree`].
#[cfg(feature = "std")]
pub fn compress_bytes_with_tree_parallel_into(
    input: &[u8],
    tree: &PivcoTree,
    opts: ByteOptions,
    threads: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let block_size = opts.resolved_block_size()?;
    let len = input.len();
    let num_blocks = len.div_ceil(block_size);
    let _ = opts.resolved_max_depth()?;
    if input.is_empty() {
        let encoded = EncodedBytes::encode_with_tree(input, tree.clone(), opts)?.to_bytes()?;
        out.extend_from_slice(&encoded);
        return Ok(());
    }
    let num_offsets = num_blocks + 1;
    let block_size_u16 =
        u16::try_from(block_size).map_err(|_| pivco_err!("Pivco block_size exceeds u16::MAX"))?;
    let trusted = tree.has_all_256;

    let num_workers = threads.min(64).min(num_blocks / 4).max(1);
    let blocks_per_worker = num_blocks.div_ceil(num_workers);

    let chunks_out: Vec<Result<(Vec<u32>, Vec<u8>)>> =
        std::thread::scope(|s| {
            enum WorkerTask<'a> {
                Spawned(std::thread::ScopedJoinHandle<'a, Result<(Vec<u32>, Vec<u8>)>>),
                Inline(Result<(Vec<u32>, Vec<u8>)>),
            }
            let mut tasks = Vec::with_capacity(num_workers.saturating_sub(1));
            for w in 1..num_workers {
                let b_start = w * blocks_per_worker;
                let b_end = ((w + 1) * blocks_per_worker).min(num_blocks);
                if b_start >= b_end {
                    break;
                }
                match std::thread::Builder::new().spawn_scoped(s, move || {
                    encode_block_range(input, block_size, b_start, b_end, opts.pha_enabled, |_| {
                        (tree, trusted, false)
                    })
                }) {
                    Ok(h) => tasks.push(WorkerTask::Spawned(h)),
                    Err(_) => tasks.push(WorkerTask::Inline(encode_block_range(
                        input,
                        block_size,
                        b_start,
                        b_end,
                        opts.pha_enabled,
                        |_| (tree, trusted, false),
                    ))),
                }
            }
            let b_end0 = blocks_per_worker.min(num_blocks);
            let first = encode_block_range(input, block_size, 0, b_end0, opts.pha_enabled, |_| {
                (tree, trusted, false)
            });
            let mut results = Vec::with_capacity(tasks.len() + 1);
            results.push(first);
            for task in tasks {
                match task {
                    WorkerTask::Spawned(h) => results.push(h.join().unwrap_or_else(|_| {
                        Err(pivco_err!("Pivco parallel encoder worker panicked"))
                    })),
                    WorkerTask::Inline(r) => results.push(r),
                }
            }
            results
        });

    let mut total_payload = 0usize;
    let mut parts = Vec::with_capacity(chunks_out.len());
    for res in chunks_out {
        let (entries, payload) = res?;
        total_payload = total_payload
            .checked_add(payload.len())
            .ok_or_else(|| pivco_err!("Pivco payload size overflow"))?;
        parts.push((entries, payload));
    }
    pivco_ensure!(
        total_payload <= BLOCK_OFFSET_MASK as usize,
        "Pivco byte payload exceeds 2 GiB offset limit"
    );

    out.reserve(ContainerHeader::BYTES + 512 + 4 * num_offsets + total_payload);
    let header_start = out.len();
    out.resize(header_start + ContainerHeader::BYTES, 0);
    let tree_start = out.len();
    tree.write_to(out);
    let write_res: Result<()> = (|| {
        let tree_len = u16::try_from(out.len() - tree_start)
            .map_err(|_| pivco_err!("PivcoTree metadata exceeds u16::MAX"))?;
        let header = ContainerHeader {
            features: FormatFeatures::NONE,
            block_size: block_size_u16,
            len: len as u64,
            tree_len,
        };
        out[header_start..header_start + ContainerHeader::BYTES]
            .copy_from_slice(&header.to_bytes()?);
        Ok(())
    })();
    if let Err(err) = write_res {
        out.truncate(header_start);
        return Err(err);
    }

    let offsets_pad = (4 - ((out.len() - header_start) & 3)) & 3;
    out.resize(out.len() + offsets_pad, 0);
    let offsets_start = out.len();
    out.resize(offsets_start + 4 * num_offsets, 0);
    let mut cursor = 0u32;
    let mut block_idx = 0usize;
    for (entries, payload) in &parts {
        for &entry in entries {
            let rel = entry & BLOCK_OFFSET_MASK;
            let raw = entry & RAW_BLOCK_BIT;
            let abs = cursor + rel;
            let p = offsets_start + 4 * (block_idx + 1);
            out[p..p + 4].copy_from_slice(&(abs | raw).to_le_bytes());
            block_idx += 1;
        }
        cursor += payload.len() as u32;
        out.extend_from_slice(payload);
    }
    Ok(())
}

#[cfg(feature = "std")]
fn encode_block_range<'a, F>(
    input: &[u8],
    block_size: usize,
    b_start: usize,
    b_end: usize,
    pha_enabled: bool,
    mut block_spec: F,
) -> Result<(Vec<u32>, Vec<u8>)>
where
    F: FnMut(usize) -> (&'a PivcoTree, bool, bool),
{
    let byte_start = b_start * block_size;
    let byte_end = (b_end * block_size).min(input.len());
    let mut enc = ByteEncoder::empty();
    let mut payload = Vec::with_capacity(payload_capacity(byte_end - byte_start, block_size));
    let mut entries = Vec::with_capacity(b_end - b_start);
    let mut probe = super::PhRawProbe::default();
    for b in b_start..b_end {
        let s = b * block_size;
        let e = (s + block_size).min(input.len());
        let (tree, trusted, force_raw) = block_spec(b);
        let entry = enc.encode_container_block(
            tree,
            &input[s..e],
            &mut probe,
            pha_enabled,
            trusted,
            force_raw,
            0,
            &mut payload,
        )?;
        entries.push(entry);
    }
    Ok((entries, payload))
}

/// Decompresses a byte container using at most `threads` scoped workers.
/// Small and all-raw inputs retain the sequential fast paths.
pub fn decompress_bytes_parallel(encoded: &[u8], threads: usize) -> Result<Vec<u8>> {
    let mut spans = InlineSpanBuf::new();
    let view = ContainerView::parse(encoded, &mut spans, &mut ())?;
    let mut out = vec![0; view.len];
    decompress_view_parallel(encoded, &view, spans.as_slice(), threads, &mut out)?;
    Ok(out)
}

/// Decompresses a byte container into `out` using at most `threads` scoped workers.
/// Returns the number of bytes written and preserves any output suffix beyond that length.
/// Small and all-raw inputs retain the sequential fast paths.
pub fn decompress_bytes_parallel_into(
    encoded: &[u8],
    threads: usize,
    out: &mut [u8],
) -> Result<usize> {
    if threads <= 1 {
        return decompress_bytes_into(encoded, out);
    }
    let mut spans = InlineSpanBuf::new();
    let view = ContainerView::parse(encoded, &mut spans, &mut ())?;
    decompress_view_parallel(encoded, &view, spans.as_slice(), threads, out)
}

fn decompress_view_parallel(
    encoded: &[u8],
    view: &ContainerView<'_>,
    extra_spans: &[(usize, usize)],
    threads: usize,
    out: &mut [u8],
) -> Result<usize> {
    pivco_ensure!(
        out.len() >= view.len,
        "Output buffer length {} < decompressed length {}",
        out.len(),
        view.len
    );
    let num_blocks = view.num_blocks();
    let workers = threads.min(64).min(num_blocks / 4).max(1);
    if workers <= 1 {
        return super::decompress_view_into(encoded, view, extra_spans, out);
    }
    let out = &mut out[..view.len];
    if view.all_blocks_raw() {
        return decompress_raw_container(encoded, view, extra_spans, out);
    }

    // Validate every tree, including unused ones. Keep compiled-tree memory bounded;
    // large catalogs are validated without tables and parsed on demand by each worker.
    let num_trees = 1 + extra_spans.len();
    let mut shared_trees = Vec::new();
    if num_trees <= 8 {
        shared_trees.reserve(num_trees);
        for t in 0..num_trees {
            let (lo, hi) = view.tree_span(t, extra_spans);
            let mut tree = PivcoTree::single_symbol(0);
            tree.parse_for_decode_into(&encoded[lo..hi])?;
            shared_trees.push(tree);
        }
    } else {
        for t in 0..num_trees {
            let (lo, hi) = view.tree_span(t, extra_spans);
            crate::tree::validate_tree_bytes(&encoded[lo..hi])?;
        }
    }
    let shared = &shared_trees;
    let blocks_per_worker = num_blocks.div_ceil(workers);
    let results = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers - 1);
        let mut results = Vec::with_capacity(workers);
        let mut rest = out;
        let mut first = None;
        let mut start = 0;
        for worker in 0..workers {
            let end = (start + blocks_per_worker).min(num_blocks);
            if start >= end {
                break;
            }
            let bytes = ((end - start) * view.block_size).min(rest.len());
            let (chunk, tail) = rest.split_at_mut(bytes);
            rest = tail;
            if worker == 0 {
                first = Some((start, end, chunk));
            } else {
                match std::thread::Builder::new().spawn_scoped(scope, move || {
                    decode_range(encoded, view, shared, extra_spans, start, end, chunk)
                }) {
                    Ok(handle) => handles.push(handle),
                    Err(_) => results.push(Err(pivco_err!(
                        "Pivco parallel decoder failed to spawn worker"
                    ))),
                }
            }
            start = end;
        }
        if let Some((start, end, chunk)) = first {
            results.push(decode_range(
                encoded,
                view,
                shared,
                extra_spans,
                start,
                end,
                chunk,
            ));
        }
        for handle in handles {
            results.push(
                handle
                    .join()
                    .unwrap_or_else(|_| Err(pivco_err!("Pivco parallel decoder worker panicked"))),
            );
        }
        results
    });
    for result in results {
        result?;
    }
    Ok(view.len)
}

fn decode_range(
    encoded: &[u8],
    view: &ContainerView<'_>,
    shared: &[PivcoTree],
    extra_spans: &[(usize, usize)],
    start: usize,
    end: usize,
    out: &mut [u8],
) -> Result<()> {
    if view.block_size.min(out.len()) <= STACK_FAST_BLOCK_SIZE {
        return decode_small_range(encoded, view, shared, extra_spans, start, end, out);
    }
    let mut ws = DecodeWorkspace::empty();
    decode_range_with(
        encoded,
        view,
        shared,
        extra_spans,
        start,
        end,
        out,
        |tree, n, wire, tail, dst| {
            ws.decode_block_symbols_exact_with_tail(tree, n, wire, tail, dst)
        },
    )
}

#[expect(
    clippy::large_stack_arrays,
    reason = "same bounded stack workspace as sequential decoding"
)]
#[inline(never)]
fn decode_small_range(
    encoded: &[u8],
    view: &ContainerView<'_>,
    shared: &[PivcoTree],
    extra_spans: &[(usize, usize)],
    start: usize,
    end: usize,
    out: &mut [u8],
) -> Result<()> {
    let mut sym_raw = [MaybeUninit::<u8>::uninit(); STACK_SYM_BYTES];
    let mut sym = LazyZeroBuf::new(&mut sym_raw);
    let mut bm = [MaybeUninit::<u8>::uninit(); STACK_BM_BYTES];
    let mut ops = [MaybeUninit::<PlanOp>::uninit(); MAX_TREE_NODES];
    let mut initialized = 0;
    decode_range_with(
        encoded,
        view,
        shared,
        extra_spans,
        start,
        end,
        out,
        |tree, n, wire, tail, dst| {
            let needed = tree.nodes.len();
            if initialized < needed {
                for op in &mut ops[initialized..needed] {
                    op.write(PlanOp::EMPTY);
                }
                initialized = needed;
            }
            // SAFETY: Every entry in ops[..initialized] was initialized above.
            let ops = unsafe {
                core::slice::from_raw_parts_mut(ops.as_mut_ptr().cast::<PlanOp>(), initialized)
            };
            decode_block_with_slices(
                tree,
                n,
                wire,
                tail,
                dst,
                &mut sym,
                ops,
                BmArena::from_uninit(&mut bm),
            )
        },
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "borrows the validated container and disjoint worker range"
)]
fn decode_range_with(
    encoded: &[u8],
    view: &ContainerView<'_>,
    shared: &[PivcoTree],
    extra_spans: &[(usize, usize)],
    start: usize,
    end: usize,
    out: &mut [u8],
    mut decode: impl FnMut(&PivcoTree, usize, &[u8], &[u8], &mut [u8]) -> Result<()>,
) -> Result<()> {
    let mut local_tree = PivcoTree::single_symbol(0);
    let mut current = usize::MAX;
    for b in start..end {
        let lo = (b - start) * view.block_size;
        let n = (out.len() - lo).min(view.block_size);
        let dst = &mut out[lo..lo + n];
        let (wire, tail) = view.block_wire_with_tail(b);
        if view.block_is_raw(b) {
            dst.copy_from_slice(&wire[..n]);
            continue;
        }
        let t = view.block_tree(b);
        let tree = if shared.is_empty() {
            if t != current {
                let (lo, hi) = view.tree_span(t, extra_spans);
                local_tree.parse_for_decode_into(&encoded[lo..hi])?;
                current = t;
            }
            &local_tree
        } else {
            &shared[t]
        };
        decode(tree, n, wire, tail, dst)?;
    }
    Ok(())
}
