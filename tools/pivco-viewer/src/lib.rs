// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! WebAssembly exports for the PIVCO format viewer.
//!
//! The viewer page holds no format knowledge of its own beyond prose: every byte range, decoded
//! value and tree it shows comes from `pivco::inspect`, which records what `pivco`'s own decoder
//! reads. This crate only encodes inputs with `pivco` and turns layouts into JSON.
//!
//! The exports use the C ABI with no generated glue: the page copies inputs into memory from
//! [`pv_alloc`], calls an export, and reads its result from [`pv_out_ptr`] and [`pv_out_len`].

use std::cell::RefCell;
use std::fmt::Write as _;

use pivco::BitmapMarker;
use pivco::ByteOptions;
use pivco::EBITS_TABLE;
use pivco::PivcoOptions;
use pivco::TreeOpcode;
use pivco::Validity;
use pivco::inspect::Buffer;
use pivco::inspect::Field;
use pivco::inspect::IntBuffers;
use pivco::inspect::Layout;
use pivco::inspect::NodeRef;
use pivco::inspect::TreeNode;
use pivco::inspect::inspect_bytes;
use pivco::inspect::inspect_ints;
use pivco::inspect::tree_nodes;
use serde_json::Value;
use serde_json::json;

thread_local! {
    static OUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn set_out(bytes: Vec<u8>) {
    OUT.with(|o| *o.borrow_mut() = bytes);
}

/// Allocates `len` bytes for the page to write an input into.
#[unsafe(no_mangle)]
pub extern "C" fn pv_alloc(len: usize) -> *mut u8 {
    let mut buf = Vec::<u8>::with_capacity(len);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

/// Frees memory from [`pv_alloc`].
///
/// # Safety
///
/// `ptr` and `len` must come from one call to [`pv_alloc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pv_free(ptr: *mut u8, len: usize) {
    // SAFETY: the caller passes a pointer and capacity from `pv_alloc`.
    drop(unsafe { Vec::from_raw_parts(ptr, 0, len) });
}

/// Start of the last result.
#[unsafe(no_mangle)]
pub extern "C" fn pv_out_ptr() -> *const u8 {
    OUT.with(|o| o.borrow().as_ptr())
}

/// Length of the last result.
#[unsafe(no_mangle)]
pub extern "C" fn pv_out_len() -> usize {
    OUT.with(|o| o.borrow().len())
}

/// # Safety
///
/// `ptr..ptr + len` must be initialized memory from [`pv_alloc`], or `len` must be `0`.
unsafe fn input<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if len == 0 {
        &[]
    } else {
        // SAFETY: guaranteed by the caller.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

/// Inspects a byte container. The result is the layout as JSON.
///
/// # Safety
///
/// As [`input`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pv_inspect_bytes(ptr: *const u8, len: usize) {
    // SAFETY: as documented.
    let bytes = unsafe { input(ptr, len) };
    set_out(inspect_bytes_json(bytes).into_bytes());
}

/// Compresses bytes into a container, with flat subtrees only if `allow_flat` is nonzero. Returns `0` with the container as the result, or `1`
/// with an error message.
///
/// # Safety
///
/// As [`input`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pv_compress_bytes(
    ptr: *const u8,
    len: usize,
    mode: u32,
    block_size: u32,
    segment_blocks: u32,
    allow_flat: u32,
) -> u32 {
    // SAFETY: as documented.
    let bytes = unsafe { input(ptr, len) };
    let mut opts = match mode {
        0 => ByteOptions::ph(),
        2 => ByteOptions::op_pha(),
        _ => ByteOptions::pha(),
    }
    .with_block_size(block_size as usize)
    .with_segment_blocks(segment_blocks as usize);
    opts.allow_flat = allow_flat != 0;
    finish(pivco::compress_bytes(bytes, opts).map_err(|e| e.to_string()))
}

/// Encodes integers written as text into integer codec buffers. Returns `0` with the buffers and
/// metadata as JSON, or `1` with an error message.
///
/// # Safety
///
/// As [`input`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pv_encode_ints(ptr: *const u8, len: usize, mode: u32, shift: u32) -> u32 {
    // SAFETY: as documented.
    let text = unsafe { input(ptr, len) };
    finish(
        encode_ints_json(&String::from_utf8_lossy(text), mode, shift as u8).map(String::into_bytes),
    )
}

/// Inspects integer codec buffers, written back to back at `ptr`: the tree, `block_headers`,
/// `tree_payload` and `raw_bits`. The result is the layout as JSON.
///
/// # Safety
///
/// `ptr` must hold the four buffers, as [`input`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pv_inspect_ints(
    ptr: *const u8,
    tree_len: usize,
    headers_len: usize,
    payload_len: usize,
    raw_len: usize,
    block_shift: u32,
    last_block_len: u32,
    features: u32,
) {
    // SAFETY: as documented.
    let all = unsafe { input(ptr, tree_len + headers_len + payload_len + raw_len) };
    let (tree, rest) = all.split_at(tree_len);
    let (block_headers, rest) = rest.split_at(headers_len);
    let (tree_payload, raw_bits) = rest.split_at(payload_len);
    let bufs = IntBuffers {
        tree,
        features: u64::from(features),
        block_shift: block_shift as u8,
        last_block_len: last_block_len as u16,
        block_headers,
        tree_payload,
        raw_bits,
    };
    set_out(inspect_ints_json(bufs).into_bytes());
}

fn finish(result: Result<Vec<u8>, String>) -> u32 {
    match result {
        Ok(out) => {
            set_out(out);
            0
        }
        Err(msg) => {
            set_out(msg.into_bytes());
            1
        }
    }
}

/// Lowercase hex of `bytes`, two digits a byte.
#[must_use]
pub fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Parses whitespace- or comma-separated non-negative integers and encodes them.
pub fn encode_ints_json(text: &str, mode: u32, block_shift: u8) -> Result<String, String> {
    let mut values = Vec::new();
    for tok in
        text.split(|c: char| c.is_whitespace() || c == ',' || c == ';' || c == '[' || c == ']')
    {
        if tok.is_empty() {
            continue;
        }
        let v: u64 = tok.parse().map_err(|_| {
            format!("`{tok}` is not a non-negative integer: the integer codec takes u64 values")
        })?;
        values.push(v);
    }
    let opts = match mode {
        0 => PivcoOptions::ph(),
        2 => PivcoOptions::op_pha(),
        _ => PivcoOptions::pha(),
    }
    .with_block_shift(block_shift);
    let enc = pivco::encode_primitive_slice(&values, false, Validity::AllValid, opts)
        .map_err(|e| e.to_string())?;
    let headers: Vec<u8> = enc
        .block_headers
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let raw: Vec<u8> = enc.raw_bits.iter().flat_map(|w| w.to_le_bytes()).collect();
    Ok(json!({
        "tree": hex(&enc.tree.to_bytes()),
        "block_headers": hex(&headers),
        "tree_payload": hex(&enc.tree_payload),
        "raw_bits": hex(&raw),
        "block_shift": enc.block_shift,
        "last_block_len": enc.last_block_len,
        "features": enc.features.bits(),
    })
    .to_string())
}

/// The layout of a byte container, as JSON.
#[must_use]
pub fn inspect_bytes_json(bytes: &[u8]) -> String {
    layout_json(&inspect_bytes(bytes), false).to_string()
}

/// The layout of integer codec buffers, as JSON.
#[must_use]
pub fn inspect_ints_json(bufs: IntBuffers<'_>) -> String {
    layout_json(&inspect_ints(bufs), true).to_string()
}

fn buffer_name(b: Buffer) -> &'static str {
    match b {
        Buffer::Container => "container",
        Buffer::Tree => "tree",
        Buffer::BlockHeaders => "block_headers",
        Buffer::TreePayload => "tree_payload",
        Buffer::RawBits => "raw_bits",
    }
}

fn node_ref(r: NodeRef) -> String {
    match r {
        NodeRef::Node(i) => format!("n{i}"),
        NodeRef::Leaf(s) => format!("l{s}"),
    }
}

fn field_json(f: Field) -> (&'static str, Value) {
    match f {
        Field::Magic => ("magic", json!({})),
        Field::Version(v) => ("version", json!({ "value": v })),
        Field::Features(v) => ("features", json!({ "value": v.bits() })),
        Field::BlockSize(v) => ("block_size", json!({ "value": v })),
        Field::Len(v) => ("len", json!({ "value": v.to_string() })),
        Field::TreeLen(v) => ("tree_len", json!({ "value": v })),
        Field::TreeOpcode {
            node,
            opcode,
            depth,
        } => {
            let (op, flat) = match opcode {
                TreeOpcode::Leaf => ("leaf", None),
                TreeOpcode::Internal => ("internal", None),
                TreeOpcode::Flat { depth } => ("flat", Some(depth)),
                _ => ("unknown", None),
            };
            (
                "opcode",
                json!({ "ref": node_ref(node), "op": op, "flat_depth": flat, "depth": depth }),
            )
        }
        Field::TreeSymbol { sym, rank } => ("symbol", json!({ "sym": sym, "rank": rank })),
        Field::FlatSymbols { node, base_rank } => (
            "flat_symbols",
            json!({ "ref": format!("n{node}"), "base_rank": base_rank }),
        ),
        Field::ExtraTrees(k) => ("extra_trees", json!({ "value": k })),
        Field::ExtraTreeLen { tree } => ("extra_tree_len", json!({ "tree": tree })),
        Field::BlockTree { block, tree } => ("block_tree", json!({ "block": block, "tree": tree })),
        Field::BlockOffset { entry, offset } => {
            ("block_offset", json!({ "entry": entry, "value": offset }))
        }
        Field::IntBlockHeader {
            entry,
            tree_byte_offset,
            raw_word_offset,
        } => (
            "block_header",
            json!({ "entry": entry, "tree_off": tree_byte_offset, "raw_off": raw_word_offset }),
        ),
        Field::BitmapMarker(m) => {
            let info = match m {
                BitmapMarker::Raw => json!({ "type": "raw" }),
                BitmapMarker::AllZero => json!({ "type": "all_zero" }),
                BitmapMarker::AllOne => json!({ "type": "all_one" }),
                BitmapMarker::SparseOnes => json!({ "type": "sparse_ones" }),
                BitmapMarker::SparseZeros => json!({ "type": "sparse_zeros" }),
                BitmapMarker::Rans { flip, table } => {
                    json!({ "type": "rans", "flip": flip, "table": table })
                }
                _ => json!({ "type": "unknown" }),
            };
            ("marker", info)
        }
        Field::RawBitmap => ("raw_bitmap", json!({})),
        Field::SparsePad => ("sparse_pad", json!({})),
        Field::SparseCount(c) => ("sparse_count", json!({ "value": c })),
        Field::SparsePositions => ("sparse_positions", json!({})),
        Field::RansPad => ("rans_pad", json!({})),
        Field::RansCodedLen(c) => ("rans_coded_len", json!({ "value": c })),
        Field::RansStates => ("rans_states", json!({})),
        Field::RansWords => ("rans_words", json!({})),
        Field::LeftLen(l) => ("left_len", json!({ "value": l })),
        Field::FlatCodes => ("flat_codes", json!({})),
        Field::BlockPad => ("block_pad", json!({})),
        Field::RawBits => ("raw_bits", json!({})),
        _ => ("unknown", json!({})),
    }
}

fn tree_node_json(n: &TreeNode) -> Value {
    match n {
        TreeNode::SingleLeaf { sym } => json!({ "k": "single", "sym": sym }),
        TreeNode::Flat { depth, symbols } => {
            json!({ "k": "flat", "depth": depth, "syms": symbols })
        }
        TreeNode::Internal { depth, left, right } => json!({
            "k": "internal", "depth": depth, "l": node_ref(*left), "r": node_ref(*right),
        }),
    }
}

fn layout_json(layout: &Layout, ints: bool) -> Value {
    let regions: Vec<Value> = layout
        .regions
        .iter()
        .map(|r| {
            let (kind, info) = field_json(r.field);
            json!([
                buffer_name(r.buffer),
                r.start,
                r.end,
                kind,
                info,
                r.tree,
                r.block,
                r.node
            ])
        })
        .collect();
    let trees: Vec<Value> = layout
        .trees
        .iter()
        .map(|t| {
            json!({
                "nodes": tree_nodes(t).iter().map(tree_node_json).collect::<Vec<_>>(),
                "rank_to_sym": t.rank_to_sym(),
                "order_preserving": t.is_order_preserving(),
            })
        })
        .collect();
    let blocks: Vec<Value> = layout
        .blocks
        .iter()
        .map(|b| {
            // Integer codec: each value's raw bits sit after the previous value's, from bit 0 of
            // the block's first word (FORMAT.md, raw bits).
            let mut raw_fields = Vec::new();
            if ints {
                let mut bit = 0usize;
                for (i, &sym) in b.symbols.iter().enumerate() {
                    let e = EBITS_TABLE.get(usize::from(sym)).copied().unwrap_or(0);
                    if e > 0 {
                        raw_fields.push(json!([bit, e, i]));
                        bit += usize::from(e);
                    }
                }
            }
            json!({
                "tree": b.tree,
                "payload": [b.payload.0, b.payload.1],
                "raw": b.raw_bits.map(|(s, e)| [s, e]),
                "visits": b.visits.iter().map(|v| json!([v.node, v.n, v.n_right])).collect::<Vec<_>>(),
                "symbols": hex(&b.symbols),
                "values": b.values.iter().map(u64::to_string).collect::<Vec<_>>(),
                "raw_fields": raw_fields,
            })
        })
        .collect();
    json!({
        "kind": if ints { "ints" } else { "bytes" },
        "error": layout.error.as_ref().map(|e| e.message().to_owned()),
        "regions": regions,
        "trees": trees,
        "blocks": blocks,
    })
}

#[cfg(test)]
mod tests {
    use super::encode_ints_json;
    use super::inspect_bytes_json;
    use serde_json::Value;

    #[test]
    fn abac_layout_has_every_byte() {
        let enc = pivco::compress_bytes(b"abac", pivco::ByteOptions::ph()).unwrap_or_default();
        let v: Value = serde_json::from_str(&inspect_bytes_json(&enc)).unwrap_or_default();
        assert_eq!(v["error"], Value::Null);
        assert_eq!(v["blocks"][0]["symbols"], "61626163");
    }

    #[test]
    fn ints_encode_from_text() {
        let out = encode_ints_json("3, 100, 3, 1000", 0, 0).unwrap_or_default();
        let v: Value = serde_json::from_str(&out).unwrap_or_default();
        assert_eq!(v["tree"], "0100030100230029");
        assert_eq!(v["raw_bits"], "041d000000000000");
    }
}
