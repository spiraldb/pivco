// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! A second, independent writer of the PIVCO wire format, written from `FORMAT.md` alone.
//!
//! It shares no code with `pivco`'s encoder, and it does not pick the cheapest encoding: the
//! caller picks the bitmap marker of every node, so it can write every byte sequence the format
//! allows, including the ones `pivco`'s encoder never emits. A decoder that disagrees with it has
//! a bug, or `FORMAT.md` does.

/// Deepest a leaf can sit: the root is depth `0`.
pub const MAX_DEPTH: u32 = 11;
/// Size of the Pow2-Bin alphabet the integer codec uses.
pub const POW2_SYMS: usize = 150;

/// A tree node, as `FORMAT.md` describes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Node {
    /// Opcode `0x00` and a symbol.
    Leaf(u8),
    /// Opcode `0x01`, the left child, then the right child.
    Internal(Box<Node>, Box<Node>),
    /// Opcode `depth` (`2..=8`) and `2^depth` symbols in code order.
    Flat { depth: u8, syms: Vec<u8> },
}

impl Node {
    /// Appends the node's pre-order serialization.
    pub fn serialize(&self, out: &mut Vec<u8>) {
        match self {
            Self::Leaf(s) => out.extend_from_slice(&[0x00, *s]),
            Self::Internal(l, r) => {
                out.push(0x01);
                l.serialize(out);
                r.serialize(out);
            }
            Self::Flat { depth, syms } => {
                out.push(*depth);
                out.extend_from_slice(syms);
            }
        }
    }

    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.serialize(&mut out);
        out
    }

    /// Appends the leaf symbols in pre-order, which is rank order.
    pub fn leaves_into(&self, out: &mut Vec<u8>) {
        match self {
            Self::Leaf(s) => out.push(*s),
            Self::Internal(l, r) => {
                l.leaves_into(out);
                r.leaves_into(out);
            }
            Self::Flat { syms, .. } => out.extend_from_slice(syms),
        }
    }

    #[must_use]
    pub fn leaves(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.leaves_into(&mut out);
        out
    }

    /// The code length of every symbol (`0` when absent). A lone leaf has length `1`, as
    /// `PivcoTree::code_lens` reports it.
    #[must_use]
    pub fn code_lens(&self) -> [u8; 256] {
        fn walk(node: &Node, depth: u8, out: &mut [u8; 256]) {
            match node {
                Node::Leaf(s) => out[usize::from(*s)] = depth,
                Node::Internal(l, r) => {
                    walk(l, depth + 1, out);
                    walk(r, depth + 1, out);
                }
                Node::Flat { depth: d, syms } => {
                    for &s in syms {
                        out[usize::from(s)] = depth + d;
                    }
                }
            }
        }
        let mut out = [0u8; 256];
        if let Self::Leaf(s) = self {
            out[usize::from(*s)] = 1;
        } else {
            walk(self, 0, &mut out);
        }
        out
    }
}

/// How a node bitmap is coded: the [`pivco::BitmapMarker`] values, named here independently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Marker {
    Raw,
    AllZero,
    AllOne,
    SparseOnes,
    SparseZeros,
    Rans { flip: bool, table: u8 },
}

impl Marker {
    #[must_use]
    pub fn byte(self) -> u8 {
        match self {
            Self::Raw => 0x00,
            Self::AllZero => 0x01,
            Self::AllOne => 0x02,
            Self::SparseOnes => 0x03,
            Self::SparseZeros => 0x04,
            Self::Rans { flip, table } => 0x80 | (u8::from(flip) << 6) | (table & 0x0F),
        }
    }
}

/// Picks the marker of each internal node of each block, and which blocks a byte container
/// stores raw.
pub trait MarkerChooser {
    /// `eligible` lists every marker `FORMAT.md` allows for an `n`-bit bitmap with `ones` one
    /// bits, `Raw` first. Returns an index into it.
    fn choose(&mut self, n: usize, ones: usize, eligible: &[Marker]) -> usize;

    /// Whether a byte-container block that a compressed payload could also code is stored raw
    /// instead. Readers accept either.
    fn raw_block(&mut self) -> bool {
        false
    }
}

/// Always `Raw`, or the constant marker when it applies: the simplest valid stream.
pub struct SimplestMarkers;

impl MarkerChooser for SimplestMarkers {
    fn choose(&mut self, _n: usize, _ones: usize, eligible: &[Marker]) -> usize {
        eligible
            .iter()
            .position(|m| matches!(m, Marker::AllZero | Marker::AllOne))
            .unwrap_or(0)
    }
}

/// The writer could not represent the stream: an `hdr_len`, `n_right`, sparse count or rANS
/// `coded_len` past `u16`, which a bad marker choice can cause. Callers drop such inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TooBig;

/// Every marker `FORMAT.md` allows for a bitmap of `n` bits with `ones` set, `Raw` first.
#[must_use]
pub fn eligible_markers(n: usize, ones: usize) -> Vec<Marker> {
    let mut out = vec![Marker::Raw];
    if ones == 0 {
        out.push(Marker::AllZero);
    }
    if ones == n {
        out.push(Marker::AllOne);
    }
    if ones >= 1 && ones * 64 <= n {
        out.push(Marker::SparseOnes);
    }
    if n - ones >= 1 && (n - ones) * 64 <= n {
        out.push(Marker::SparseZeros);
    }
    for flip in [false, true] {
        for table in 0..16 {
            out.push(Marker::Rans { flip, table });
        }
    }
    out
}

/// Writes one block payload for `values` and its zero padding to a multiple of 4 bytes. Every
/// value must be a leaf of `tree`.
pub fn write_block(
    tree: &Node,
    values: &[u8],
    chooser: &mut dyn MarkerChooser,
    out: &mut Vec<u8>,
) -> Result<(), TooBig> {
    // Leaves are numbered in pre-order, so every subtree holds a contiguous range of ranks and an
    // internal node routes by comparing a rank with the first rank of its right child.
    let mut rank_of = [u16::MAX; 256];
    for (r, s) in tree.leaves().into_iter().enumerate() {
        rank_of[usize::from(s)] = r as u16;
    }
    let ranks: Vec<u16> = values
        .iter()
        .map(|&v| {
            let r = rank_of[usize::from(v)];
            assert!(r != u16::MAX, "value {v} is not a leaf of the tree");
            r
        })
        .collect();
    let start = out.len();
    match tree {
        // A leaf root's block is empty, and a flat root's is its packed codes, with no header.
        Node::Leaf(_) => {}
        Node::Flat { depth, .. } => out.extend_from_slice(&flat_codes(*depth, 0, &ranks)),
        Node::Internal(..) => {
            let mut headers = Vec::new();
            let mut body = Vec::new();
            write_node(tree, 0, &ranks, chooser, &mut headers, &mut body)?;
            let hdr_len = u16::try_from(headers.len()).map_err(|_| TooBig)?;
            out.extend_from_slice(&hdr_len.to_le_bytes());
            out.extend_from_slice(&headers);
            pad_to(out, start, 4);
            out.extend_from_slice(&body);
        }
    }
    pad_to(out, start, 4);
    Ok(())
}

/// Zero bytes after `start` up to a multiple of `align`.
fn pad_to(out: &mut Vec<u8>, start: usize, align: usize) {
    while !(out.len() - start).is_multiple_of(align) {
        out.push(0);
    }
}

/// A flat subtree's codes: rank minus `lo`, `depth` bits each, LSB-first.
fn flat_codes(depth: u8, lo: u16, ranks: &[u16]) -> Vec<u8> {
    let mut bits = BitWriter::default();
    for &r in ranks {
        bits.put(u64::from(r - lo), u32::from(depth));
    }
    bits.into_bytes()
}

impl Node {
    /// Number of leaves.
    #[must_use]
    pub fn leaf_count(&self) -> usize {
        match self {
            Self::Leaf(_) => 1,
            Self::Internal(l, r) => l.leaf_count() + r.leaf_count(),
            Self::Flat { syms, .. } => syms.len(),
        }
    }
}

/// Writes the pre-order walk of `node`, whose leaves have ranks from `lo`, for values of the given
/// ranks: node metadata to `headers` and bitmaps and flat codes to `body`.
fn write_node(
    node: &Node,
    lo: u16,
    ranks: &[u16],
    chooser: &mut dyn MarkerChooser,
    headers: &mut Vec<u8>,
    body: &mut Vec<u8>,
) -> Result<(), TooBig> {
    let n = ranks.len();
    if n == 0 {
        return Ok(());
    }
    match node {
        Node::Leaf(_) => {}
        Node::Flat { depth, .. } => body.extend_from_slice(&flat_codes(*depth, lo, ranks)),
        Node::Internal(left, right) => {
            let mid = lo + left.leaf_count() as u16;
            let mut bm = vec![0u8; n.div_ceil(8)];
            let (mut lv, mut rv) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for (i, &r) in ranks.iter().enumerate() {
                if r < mid {
                    lv.push(r);
                } else {
                    bm[i / 8] |= 1 << (i % 8);
                    rv.push(r);
                }
            }
            let both_leaves = matches!(**left, Node::Leaf(_)) && matches!(**right, Node::Leaf(_));
            let eligible = eligible_markers(n, rv.len());
            let pick = chooser.choose(n, rv.len(), &eligible);
            let marker = eligible[pick.min(eligible.len() - 1)];
            write_bitmap(marker, &bm, n, rv.len(), both_leaves, headers, body)?;
            write_node(left, lo, &lv, chooser, headers, body)?;
            write_node(right, mid, &rv, chooser, headers, body)?;
        }
    }
    Ok(())
}

/// Writes an `n`-bit bitmap with `ones` set bits and `marker`, which must be eligible for it: the
/// marker, `n_right` and any count or length to `headers`, the bitmap itself to `body`.
pub fn write_bitmap(
    marker: Marker,
    bm: &[u8],
    n: usize,
    ones: usize,
    both_leaves: bool,
    headers: &mut Vec<u8>,
    body: &mut Vec<u8>,
) -> Result<(), TooBig> {
    let u16_of = |v: usize| u16::try_from(v).map(u16::to_le_bytes).map_err(|_| TooBig);
    headers.push(marker.byte());
    if matches!(marker, Marker::AllZero | Marker::AllOne) {
        return Ok(());
    }
    if !both_leaves {
        headers.extend_from_slice(&u16_of(ones)?);
    }
    let bit = |i: usize| (bm[i / 8] >> (i % 8)) & 1;
    match marker {
        Marker::Raw => body.extend_from_slice(&bm[..n.div_ceil(8)]),
        Marker::AllZero | Marker::AllOne => unreachable!(),
        Marker::SparseOnes | Marker::SparseZeros => {
            let want = u8::from(marker == Marker::SparseOnes);
            let positions: Vec<u16> = (0..n)
                .filter(|&i| bit(i) == want)
                .map(|i| i as u16)
                .collect();
            // Without `n_right` the count is not implied, so it is written.
            if both_leaves {
                headers.extend_from_slice(&u16_of(positions.len())?);
            }
            pad_to(body, 0, 2);
            for p in positions {
                body.extend_from_slice(&p.to_le_bytes());
            }
        }
        Marker::Rans { flip, table } => {
            let (states, words) = rans_encode(bm, n, flip, table);
            headers.extend_from_slice(&u16_of(128 + 2 * words.len())?);
            pad_to(body, 0, 4);
            for st in states {
                body.extend_from_slice(&st.to_le_bytes());
            }
            for w in words {
                body.extend_from_slice(&w.to_le_bytes());
            }
        }
    }
    Ok(())
}

/// LSB-first bit packer.
#[derive(Default)]
pub struct BitWriter {
    bytes: Vec<u8>,
    acc: u128,
    bits: u32,
    len: usize,
}

impl BitWriter {
    /// Appends the low `width` (`<= 64`) bits of `value`.
    pub fn put(&mut self, value: u64, width: u32) {
        let v = if width == 64 {
            value
        } else {
            value & ((1u64 << width) - 1)
        };
        self.acc |= u128::from(v) << self.bits;
        self.bits += width;
        self.len += width as usize;
        while self.bits >= 64 {
            self.bytes
                .extend_from_slice(&(self.acc as u64).to_le_bytes());
            self.acc >>= 64;
            self.bits -= 64;
        }
    }

    #[must_use]
    pub fn bit_len(&self) -> usize {
        self.len
    }

    /// The bytes, `ceil(bit_len / 8)` of them, with the unused high bits of the last one zero.
    #[must_use]
    pub fn into_bytes(mut self) -> Vec<u8> {
        let tail = (self.bits as usize).div_ceil(8);
        self.bytes
            .extend_from_slice(&(self.acc as u64).to_le_bytes()[..tail]);
        self.bytes
    }
}

// ---------------------------------------------------------------------------------------------
// Static byte-rANS, from "rANS bitmaps" in FORMAT.md.

const PROB_BITS: u32 = 11;
const M: u64 = 1 << PROB_BITS;
const L: u32 = 1 << 15;
const LANES: usize = 32;

/// The frequencies of static table `table`, built exactly as `FORMAT.md` steps 1 and 2 say.
#[must_use]
pub fn bernoulli_freqs(table: u8) -> [u32; 256] {
    let p = u64::from(table) + 1;
    let q = 64 - p;
    let total: i128 = 1 << 48;
    let mut f = [0u32; 256];
    let mut r = [0i128; 256];
    for b in 0..256usize {
        let k = (b as u8).count_ones();
        let w = i128::from(p.pow(k) * q.pow(8 - k));
        let fl = (w * i128::from(M as u32) / total).max(1);
        f[b] = fl as u32;
        r[b] = w * i128::from(M as u32) - fl * total;
    }
    let mut sum: u64 = f.iter().map(|&x| u64::from(x)).sum();
    if sum < M {
        let mut order: Vec<usize> = (0..256).collect();
        order.sort_by(|&a, &b| r[b].cmp(&r[a]).then(a.cmp(&b)));
        for &b in &order[..(M - sum) as usize] {
            f[b] += 1;
        }
    } else if sum > M {
        let mut order: Vec<usize> = (0..256).collect();
        order.sort_by(|&a, &b| r[a].cmp(&r[b]).then(f[b].cmp(&f[a])).then(a.cmp(&b)));
        while sum > M {
            for &b in &order {
                if sum == M {
                    break;
                }
                if f[b] > 1 {
                    f[b] -= 1;
                    sum -= 1;
                }
            }
        }
    }
    f
}

fn tables() -> &'static [[u32; 256]; 16] {
    static TABLES: std::sync::OnceLock<[[u32; 256]; 16]> = std::sync::OnceLock::new();
    TABLES.get_or_init(|| core::array::from_fn(|t| bernoulli_freqs(t as u8)))
}

/// Encodes an `n`-bit bitmap with 32 interleaved lanes, returning the initial decoder states and
/// the renormalization words in the order the decoder reads them.
#[must_use]
pub fn rans_encode(bm: &[u8], n: usize, flip: bool, table: u8) -> ([u32; LANES], Vec<u16>) {
    let f = &tables()[usize::from(table)];
    let mut c = [0u32; 257];
    for b in 0..256 {
        c[b + 1] = c[b] + f[b];
    }
    let nbytes = n.div_ceil(8);
    let stripes = nbytes.div_ceil(LANES);
    let mut data = vec![0u8; stripes * LANES];
    for (i, d) in data[..nbytes].iter_mut().enumerate() {
        *d = bm[i] ^ if flip { 0xFF } else { 0 };
    }
    if !n.is_multiple_of(8) {
        data[nbytes - 1] &= (1u8 << (n % 8)) - 1;
    }
    let mut states = [L; LANES];
    let mut emitted = Vec::new();
    for s in (0..stripes).rev() {
        for lane in (0..LANES).rev() {
            let b = usize::from(data[s * LANES + lane]);
            let (freq, cum) = (f[b], c[b]);
            let mut x = states[lane];
            let x_max = ((L >> PROB_BITS) << 16) * freq;
            if x >= x_max {
                emitted.push(x as u16);
                x >>= 16;
            }
            states[lane] = ((x / freq) << PROB_BITS) + (x % freq) + cum;
        }
    }
    emitted.reverse();
    (states, emitted)
}

// ---------------------------------------------------------------------------------------------
// Byte container.

/// A byte container's parts, before serialization.
pub struct ByteContainer<'a> {
    /// The first tree, then any extra trees. More than one sets `SEGMENT_TREES`.
    pub trees: &'a [Node],
    /// Tree index per block; ignored with one tree.
    pub block_trees: &'a [u16],
    pub block_size: usize,
    pub values: &'a [u8],
}

impl ByteContainer<'_> {
    pub fn write(&self, chooser: &mut dyn MarkerChooser) -> Result<Vec<u8>, TooBig> {
        let segmented = self.trees.len() > 1;
        let first = self.trees[0].to_bytes();
        let mut out = Vec::new();
        out.extend_from_slice(b"PVCO");
        out.push(1);
        out.push(0);
        out.extend_from_slice(&(self.block_size as u16).to_le_bytes());
        out.extend_from_slice(&(self.values.len() as u64).to_le_bytes());
        out.extend_from_slice(&u32::from(segmented).to_le_bytes());
        out.extend_from_slice(&(first.len() as u16).to_le_bytes());
        out.extend_from_slice(&[0, 0]);
        out.extend_from_slice(&first);
        if segmented {
            out.extend_from_slice(&((self.trees.len() - 1) as u16).to_le_bytes());
            for t in &self.trees[1..] {
                let b = t.to_bytes();
                out.extend_from_slice(&(b.len() as u16).to_le_bytes());
                out.extend_from_slice(&b);
            }
            for &t in self.block_trees {
                out.extend_from_slice(&t.to_le_bytes());
            }
        }
        if self.values.is_empty() {
            return Ok(out);
        }
        pad_to(&mut out, 0, 4);
        let mut payload = Vec::new();
        let mut offsets = vec![0u32];
        for (b, chunk) in self.values.chunks(self.block_size).enumerate() {
            let t = if segmented {
                usize::from(self.block_trees[b])
            } else {
                0
            };
            let start = payload.len();
            let raw = chooser.raw_block();
            if raw {
                payload.extend_from_slice(chunk);
                pad_to(&mut payload, start, 4);
            } else {
                write_block(&self.trees[t], chunk, chooser, &mut payload)?;
            }
            let off = u32::try_from(payload.len())
                .ok()
                .filter(|&o| o < 1 << 31)
                .ok_or(TooBig)?;
            offsets.push(off | (u32::from(raw) << 31));
        }
        for o in offsets {
            out.extend_from_slice(&o.to_le_bytes());
        }
        out.extend_from_slice(&payload);
        Ok(out)
    }
}

// ---------------------------------------------------------------------------------------------
// Integer codec.

/// Pow2-Bin: `(symbol, extra_bits, raw)` of `u`.
#[must_use]
pub fn pow2_bin(u: u64) -> (u8, u32, u64) {
    if u < 32 {
        return (u as u8, 0, 0);
    }
    let k = 63 - u.leading_zeros();
    let e = k - 1;
    let msb2 = u >> e;
    let sym = 32 + 2 * (k - 5) + (msb2 as u32 - 2);
    (sym as u8, e, u & ((1u64 << e) - 1))
}

/// Extra bits of symbol `s < 150`.
#[must_use]
pub fn extra_bits(s: u8) -> u32 {
    if s < 32 { 0 } else { u32::from(s - 24) >> 1 }
}

/// The smallest value with symbol `s < 150`.
#[must_use]
pub fn base_value(s: u8) -> u64 {
    if s < 32 {
        u64::from(s)
    } else {
        (2 + u64::from((s - 32) & 1)) << extra_bits(s)
    }
}

/// The three integer-codec buffers and the host metadata, as `FORMAT.md` lays them out.
pub struct IntBuffers {
    pub tree: Vec<u8>,
    pub block_shift: u8,
    pub last_block_len: u16,
    pub has_extra_bits: bool,
    pub block_headers: Vec<u8>,
    pub tree_payload: Vec<u8>,
    pub raw_bits: Vec<u8>,
}

impl IntBuffers {
    /// Encodes `values`, each of whose symbols must be a leaf of `tree` (symbols `< 150`).
    pub fn write(
        tree: &Node,
        block_shift: u8,
        values: &[u64],
        chooser: &mut dyn MarkerChooser,
    ) -> Result<Self, TooBig> {
        let has_extra_bits = tree.leaves().iter().any(|&s| s >= 32);
        let bv = 1usize << block_shift;
        let mut out = Self {
            tree: tree.to_bytes(),
            block_shift,
            last_block_len: 0,
            has_extra_bits,
            block_headers: Vec::new(),
            tree_payload: Vec::new(),
            raw_bits: Vec::new(),
        };
        if values.is_empty() {
            return Ok(out);
        }
        let push_header = |out: &mut Self| {
            let tree_off = out.tree_payload.len() as u32;
            out.block_headers.extend_from_slice(&tree_off.to_le_bytes());
            if has_extra_bits {
                let words = (out.raw_bits.len() / 8) as u32;
                out.block_headers.extend_from_slice(&words.to_le_bytes());
            }
        };
        for block in values.chunks(bv) {
            push_header(&mut out);
            let mut syms = Vec::with_capacity(block.len());
            let mut raw = BitWriter::default();
            for &v in block {
                let (s, e, r) = pow2_bin(v);
                syms.push(s);
                raw.put(r, e);
            }
            write_block(tree, &syms, chooser, &mut out.tree_payload)?;
            if has_extra_bits {
                let mut bytes = raw.into_bytes();
                bytes.resize(bytes.len().div_ceil(8) * 8, 0);
                out.raw_bits.extend_from_slice(&bytes);
            }
            out.last_block_len = block.len() as u16;
        }
        push_header(&mut out);
        Ok(out)
    }

    #[must_use]
    pub fn num_blocks(&self) -> usize {
        let stride = if self.has_extra_bits { 8 } else { 4 };
        (self.block_headers.len() / stride).saturating_sub(1)
    }
}
