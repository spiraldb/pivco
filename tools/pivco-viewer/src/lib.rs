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
use pivco::TreeOpcode;
use pivco::inspect::Field;
use pivco::inspect::Layout;
use pivco::inspect::Limits;
use pivco::inspect::NodeBitmap;
use pivco::inspect::NodeRef;
use pivco::inspect::TreeNode;
use pivco::inspect::inspect_bytes_limited;
use pivco::inspect::tree_nodes;
use serde_json::Value;
use serde_json::json;

/// Most bytes the page compresses or decodes: the layout of every decoded byte goes to the page
/// as JSON, so larger inputs could exhaust the tab.
pub const MAX_LEN: usize = 4 << 20;

/// What the page inspects: [`MAX_LEN`] decoded bytes, and at most one tree per 4 KiB of them.
const LIMITS: Limits = Limits {
    max_len: MAX_LEN,
    max_trees: 1024,
};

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

/// Compresses bytes into a container, with flat subtrees only if `allow_flat` is nonzero.
/// Returns `0` with the container as the result, or `1` with an error message.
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
    if bytes.len() > MAX_LEN {
        return finish(Err(format!(
            "{} bytes is over the viewer's {MAX_LEN}-byte limit",
            bytes.len()
        )));
    }
    let opts = match mode {
        0 => ByteOptions::ph(),
        2 => ByteOptions::op_pha(),
        _ => ByteOptions::pha(),
    }
    .with_block_size(block_size as usize)
    .with_segment_blocks(segment_blocks as usize)
    .with_allow_flat(allow_flat != 0);
    finish(pivco::compress_bytes(bytes, opts).map_err(|e| e.to_string()))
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

/// The layout of a byte container, as JSON.
#[must_use]
pub fn inspect_bytes_json(bytes: &[u8]) -> String {
    layout_json(&inspect_bytes_limited(bytes, LIMITS)).to_string()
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
        Field::HeaderReserved => ("header_reserved", json!({})),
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
                TreeOpcode::VerticalFlat { depth } => ("vertical", Some(depth)),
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
        Field::OffsetsPad => ("offsets_pad", json!({})),
        Field::HeaderOffset { entry, offset } => {
            ("header_offset", json!({ "entry": entry, "value": offset }))
        }
        Field::BlockOffset {
            entry,
            offset,
            is_raw,
        } => (
            "block_offset",
            json!({ "entry": entry, "value": offset, "raw": is_raw }),
        ),
        Field::BitmapMarker(m) => {
            let info = match m {
                BitmapMarker::Raw => json!({ "type": "raw" }),
                BitmapMarker::AllZero => json!({ "type": "all_zero" }),
                BitmapMarker::AllOne => json!({ "type": "all_one" }),
                BitmapMarker::SparseOnes => json!({ "type": "sparse_ones" }),
                BitmapMarker::SparseZeros => json!({ "type": "sparse_zeros" }),
                BitmapMarker::MaskedZeros => json!({ "type": "masked_zeros" }),
                BitmapMarker::MaskedOnes => json!({ "type": "masked_ones" }),
                BitmapMarker::MaskedRepeat => json!({ "type": "masked_repeat" }),
                BitmapMarker::Rans { flip, table } => {
                    json!({ "type": "rans", "flip": flip, "table": table })
                }
                _ => json!({ "type": "unknown" }),
            };
            ("marker", info)
        }
        Field::NRight(v) => ("n_right", json!({ "value": v })),
        Field::RawBitmap => ("raw_bitmap", json!({})),
        Field::SparsePad => ("sparse_pad", json!({})),
        Field::SparseCount(c) => ("sparse_count", json!({ "value": c })),
        Field::SparsePositions => ("sparse_positions", json!({})),
        Field::MaskedCount(c) => ("masked_count", json!({ "value": c })),
        Field::MaskedMask => ("masked_mask", json!({})),
        Field::MaskedBytes => ("masked_bytes", json!({})),
        Field::RansPad => ("rans_pad", json!({})),
        Field::RansCodedLen(c) => ("rans_coded_len", json!({ "value": c })),
        Field::RansStates => ("rans_states", json!({})),
        Field::RansWords => ("rans_words", json!({})),
        Field::FlatCodes => ("flat_codes", json!({})),
        Field::RawBlock => ("raw_block", json!({})),
        Field::BlockPad => ("block_pad", json!({})),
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

/// A node's dense bitmap as hex, with its rANS steps as `[byte, state, word]` (`word` is `-1`
/// when the lane read none).
fn bitmap_json(b: &NodeBitmap) -> Value {
    json!({
        "node": b.node,
        "bits": hex(&b.bits),
        "rans": b.rans_steps.iter().map(|s| json!([s.byte, s.state, s.word.map_or(-1, |w| w as i64)])).collect::<Vec<_>>(),
    })
}

fn layout_json(layout: &Layout) -> Value {
    let regions: Vec<Value> = layout
        .regions
        .iter()
        .map(|r| {
            let (kind, info) = field_json(r.field);
            json!([r.start, r.end, kind, info, r.tree, r.block, r.node])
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
            json!({
                "tree": b.tree,
                "raw": b.is_raw,
                "headers": b.headers,
                "body": b.body,
                "visits": b.visits.iter().map(|v| json!([v.node, v.n, v.n_right])).collect::<Vec<_>>(),
                "bitmaps": b.bitmaps.iter().map(bitmap_json).collect::<Vec<_>>(),
                "symbols": hex(&b.symbols),
            })
        })
        .collect();
    json!({
        "error": layout.error.as_ref().map(|e| e.message().to_owned()),
        "regions": regions,
        "trees": trees,
        "blocks": blocks,
    })
}

#[cfg(test)]
mod tests {
    use super::inspect_bytes_json;
    use serde_json::Value;

    #[test]
    fn abac_layout_has_bitmaps_and_separate_spans() {
        let enc_raw = pivco::compress_bytes(b"abac", pivco::ByteOptions::ph()).unwrap();
        let v_raw: Value = serde_json::from_str(&inspect_bytes_json(&enc_raw)).unwrap();
        assert_eq!(v_raw["error"], Value::Null);
        assert_eq!(v_raw["blocks"][0]["raw"], true);
        assert_eq!(v_raw["blocks"][0]["symbols"], "61626163");
        assert_eq!(v_raw["blocks"][0]["headers"], serde_json::json!([52, 52]));
        assert_eq!(v_raw["blocks"][0]["body"], serde_json::json!([48, 52]));
        assert!(v_raw["regions"].as_array().is_some_and(|regs| {
            regs.iter().any(|r| {
                r[2] == "block_offset"
                    && r[3]["entry"] == 1
                    && r[3]["value"] == 4
                    && r[3]["raw"] == true
            })
        }));

        let input = b"abac".repeat(8);
        let enc = pivco::compress_bytes(&input, pivco::ByteOptions::ph()).unwrap();
        let v: Value = serde_json::from_str(&inspect_bytes_json(&enc)).unwrap();
        assert_eq!(v["error"], Value::Null);
        assert_eq!(v["blocks"][0]["raw"], false);
        // The decoder can report children before the root.
        assert!(v["blocks"][0]["bitmaps"].as_array().is_some_and(|bitmaps| {
            bitmaps
                .iter()
                .any(|b| b["node"] == 0 && b["bits"] == "aaaaaaaa")
        }));

        assert_eq!(v["blocks"][0]["body"], serde_json::json!([48, 56]));
        assert_eq!(v["blocks"][0]["headers"], serde_json::json!([56, 60]));
    }

    #[test]
    fn two_padded_bodies_precede_unpadded_headers() {
        let opts = pivco::ByteOptions::ph().with_block_size(32);
        let enc = pivco::compress_bytes(&b"ab".repeat(32), opts).unwrap();
        let v: Value = serde_json::from_str(&inspect_bytes_json(&enc)).unwrap();
        assert_eq!(v["error"], Value::Null);
        let fields: Vec<_> = v["regions"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| matches!(r[2].as_str(), Some("header_offset" | "block_offset")))
            .map(|r| (r[2].as_str().unwrap(), r[3]["value"].as_u64().unwrap()))
            .collect();
        assert_eq!(
            fields,
            [
                ("header_offset", 0),
                ("block_offset", 0),
                ("header_offset", 1),
                ("block_offset", 4),
                ("header_offset", 2),
                ("block_offset", 8),
            ]
        );
        assert_eq!(v["blocks"][0]["body"], serde_json::json!([56, 60]));
        assert_eq!(v["blocks"][1]["body"], serde_json::json!([60, 64]));
        assert_eq!(v["blocks"][0]["headers"], serde_json::json!([64, 65]));
        assert_eq!(v["blocks"][1]["headers"], serde_json::json!([65, 66]));
        assert_eq!(enc.len(), 66);
    }

    #[test]
    fn vertical_opcode_identifies_the_flat_node() {
        let tree = pivco::PivcoTree::from_bytes(&[0x12, 0, 1, 2, 3]).unwrap();
        let input = [0, 1, 2, 3].repeat(64);
        let enc =
            pivco::EncodedBytes::encode_with_tree(&input, tree, pivco::ByteOptions::ph()).unwrap();
        let v: Value = serde_json::from_str(&inspect_bytes_json(&enc.to_bytes().unwrap())).unwrap();
        assert_eq!(v["error"], Value::Null);
        assert_eq!(v["blocks"][0]["symbols"], super::hex(&input));
        assert!(v["regions"].as_array().is_some_and(|regs| {
            regs.iter().any(|r| {
                r[2] == "opcode"
                    && r[3]["op"] == "vertical"
                    && r[3]["ref"] == "n0"
                    && r[3]["flat_depth"] == 2
                    && r[4] == 0
            })
        }));
    }
}
