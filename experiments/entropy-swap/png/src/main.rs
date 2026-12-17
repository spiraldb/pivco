//! PNG: replace DEFLATE's Huffman stage with pivco, keeping the LZ77 parse of the original file.
//!
//! For each PNG: concatenate IDAT, inflate it with a token-recording inflater, turn the LZ77
//! tokens into zstd-style sequence streams (literals, literal-run codes, match-length codes,
//! distance codes, raw extra bits), code every stream with pivco, and time the DEFLATE layer
//! end to end: libdeflate / zlib-rs inflate vs pivco decode + sequence execution.
//!
//! Usage: png-lab [--pvst-dir DIR] [--json out.jsonl] FILE.png...

use std::fmt::Write as _;
use std::time::Instant;

use pivco::ByteDecoder;
use pivco::ByteEncoder;
use pivco::ByteOptions;

// ---------------------------------------------------------------- PNG container

struct Png {
    zlib: Vec<u8>,
    width: usize,
    height: usize,
    /// Bytes per complete pixel (at least 1), the PNG filter's `bpp`.
    bpp: usize,
    /// Bytes per filtered row including the filter-type byte.
    stride: usize,
}

fn parse_png(b: &[u8]) -> Png {
    assert_eq!(&b[..8], b"\x89PNG\r\n\x1a\n", "not a PNG");
    let mut p = 8;
    let mut zlib = Vec::new();
    let (mut width, mut height, mut bpp, mut stride) = (0, 0, 0, 0);
    while p + 8 <= b.len() {
        let len = u32::from_be_bytes(b[p..p + 4].try_into().expect("len")) as usize;
        let ty = &b[p + 4..p + 8];
        let data = &b[p + 8..p + 8 + len];
        match ty {
            b"IHDR" => {
                width = u32::from_be_bytes(data[0..4].try_into().expect("w")) as usize;
                height = u32::from_be_bytes(data[4..8].try_into().expect("h")) as usize;
                let depth = data[8] as usize;
                let channels = match data[9] {
                    0 | 3 => 1,
                    2 => 3,
                    4 => 2,
                    6 => 4,
                    c => panic!("color type {c}"),
                };
                assert_eq!(data[12], 0, "interlaced PNGs not supported");
                let bits = depth * channels;
                bpp = bits.div_ceil(8).max(1);
                stride = 1 + (width * bits).div_ceil(8);
            }
            b"IDAT" => zlib.extend_from_slice(data),
            _ => {}
        }
        p += 12 + len;
    }
    Png { zlib, width, height, bpp, stride }
}

// ---------------------------------------------------------------- token-recording inflater

struct Bits<'a> {
    b: &'a [u8],
    pos: usize, // bit position
}

impl Bits<'_> {
    fn bit(&mut self) -> u32 {
        let v = (self.b[self.pos >> 3] >> (self.pos & 7)) & 1;
        self.pos += 1;
        u32::from(v)
    }
    fn bits(&mut self, n: u32) -> u32 {
        let mut v = 0;
        for i in 0..n {
            v |= self.bit() << i;
        }
        v
    }
}

/// Canonical Huffman decoder (puff-style: counts per length + sorted symbols).
struct Huff {
    count: [u16; 16],
    symbol: Vec<u16>,
}

impl Huff {
    fn new(lengths: &[u8]) -> Self {
        let mut count = [0u16; 16];
        for &l in lengths {
            count[l as usize] += 1;
        }
        count[0] = 0;
        let mut offs = [0u16; 16];
        for l in 1..15 {
            offs[l + 1] = offs[l] + count[l];
        }
        let mut symbol = vec![0u16; lengths.len()];
        for (s, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbol[offs[l as usize] as usize] = s as u16;
                offs[l as usize] += 1;
            }
        }
        Self { count, symbol }
    }
    fn decode(&self, br: &mut Bits) -> u16 {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= br.bit() as i32;
            let count = i32::from(self.count[len]);
            if code - count < first {
                return self.symbol[(index + (code - first)) as usize];
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        panic!("bad huffman code");
    }
}

const LBASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEXT: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DBASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DEXT: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

#[derive(Clone, Copy)]
enum Tok {
    Lit(u8),
    Match { len: u16, dist: u16 },
}

struct Block {
    toks: Vec<Tok>,
    bits: usize,
    header_bits: usize,
    kind: u32,
}

fn inflate_tokens(z: &[u8]) -> (Vec<Block>, Vec<u8>) {
    let mut br = Bits { b: &z[2..], pos: 0 };
    let mut out = Vec::new();
    let mut blocks = Vec::new();
    loop {
        let start = br.pos;
        let last = br.bit();
        let kind = br.bits(2);
        let mut toks = Vec::new();
        let header_bits;
        match kind {
            0 => {
                br.pos = (br.pos + 7) & !7;
                let len = br.bits(16) as usize;
                br.bits(16);
                header_bits = br.pos - start;
                for _ in 0..len {
                    let v = br.bits(8) as u8;
                    out.push(v);
                    toks.push(Tok::Lit(v));
                }
            }
            1 | 2 => {
                let (lit, dist) = if kind == 1 {
                    let mut l = [0u8; 288];
                    l[..144].fill(8);
                    l[144..256].fill(9);
                    l[256..280].fill(7);
                    l[280..].fill(8);
                    (Huff::new(&l), Huff::new(&[5u8; 30]))
                } else {
                    let hlit = br.bits(5) as usize + 257;
                    let hdist = br.bits(5) as usize + 1;
                    let hclen = br.bits(4) as usize + 4;
                    const ORD: [usize; 19] =
                        [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                    let mut cl = [0u8; 19];
                    for &o in &ORD[..hclen] {
                        cl[o] = br.bits(3) as u8;
                    }
                    let clh = Huff::new(&cl);
                    let mut lens = Vec::with_capacity(hlit + hdist);
                    while lens.len() < hlit + hdist {
                        let s = clh.decode(&mut br);
                        match s {
                            0..=15 => lens.push(s as u8),
                            16 => {
                                let prev = *lens.last().expect("repeat");
                                let n = 3 + br.bits(2);
                                lens.extend(std::iter::repeat_n(prev, n as usize));
                            }
                            17 => lens.extend(std::iter::repeat_n(0, 3 + br.bits(3) as usize)),
                            _ => lens.extend(std::iter::repeat_n(0, 11 + br.bits(7) as usize)),
                        }
                    }
                    (Huff::new(&lens[..hlit]), Huff::new(&lens[hlit..]))
                };
                header_bits = br.pos - start;
                loop {
                    let s = lit.decode(&mut br);
                    if s < 256 {
                        out.push(s as u8);
                        toks.push(Tok::Lit(s as u8));
                    } else if s == 256 {
                        break;
                    } else {
                        let i = (s - 257) as usize;
                        let len = LBASE[i] + br.bits(u32::from(LEXT[i])) as u16;
                        let d = dist.decode(&mut br) as usize;
                        let dist = DBASE[d] + br.bits(u32::from(DEXT[d])) as u16;
                        let from = out.len() - dist as usize;
                        for k in 0..len as usize {
                            out.push(out[from + k]);
                        }
                        toks.push(Tok::Match { len, dist });
                    }
                }
            }
            _ => panic!("bad block type"),
        }
        blocks.push(Block { toks, bits: br.pos - start, header_bits, kind });
        if last == 1 {
            break;
        }
    }
    (blocks, out)
}

// ---------------------------------------------------------------- sequence streams

fn len_code(len: u16) -> (u8, u32, u32) {
    let i = LBASE.iter().rposition(|&b| b <= len).expect("len");
    let i = if len == 258 { 28 } else { i.min(27) };
    (i as u8, u32::from(LEXT[i]), u32::from(len - LBASE[i]))
}
fn dist_code(dist: u16) -> (u8, u32, u32) {
    let i = DBASE.iter().rposition(|&b| b <= dist).expect("dist");
    (i as u8, u32::from(DEXT[i]), u32::from(dist - DBASE[i]))
}
/// Hybrid uint: values < 16 are their own token, larger ones send their top two bits as the
/// token and the rest raw. Returns (token, extra bit count, extra bits).
fn hybrid(v: u32) -> (u8, u32, u32) {
    if v < 16 {
        return (v as u8, 0, 0);
    }
    let n = 31 - v.leading_zeros(); // >= 4
    let tok = 16 + (n - 4) * 2 + ((v >> (n - 1)) & 1);
    (tok as u8, n - 1, v & ((1 << (n - 1)) - 1))
}
fn unhybrid(tok: u8, extra: &mut BitReader) -> u32 {
    if tok < 16 {
        return u32::from(tok);
    }
    let t = u32::from(tok) - 16;
    let n = t / 2 + 4;
    let top = 2 | (t & 1);
    (top << (n - 1)) | extra.read(n - 1)
}

#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    nbits: u64,
}
impl BitWriter {
    fn put(&mut self, n: u32, v: u32) {
        for i in 0..n {
            if self.nbits % 8 == 0 {
                self.bytes.push(0);
            }
            *self.bytes.last_mut().expect("byte") |= (((v >> i) & 1) as u8) << (self.nbits % 8);
            self.nbits += 1;
        }
    }
}

/// Fast LSB-first reader over raw extra bits (decode side).
struct BitReader<'a> {
    b: &'a [u8],
    pos: usize,
}
impl BitReader<'_> {
    #[inline]
    fn read(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let i = self.pos >> 3;
        let mut w = [0u8; 8];
        let avail = (self.b.len() - i).min(8);
        w[..avail].copy_from_slice(&self.b[i..i + avail]);
        let v = (u64::from_le_bytes(w) >> (self.pos & 7)) as u32 & ((1u32 << n) - 1);
        self.pos += n as usize;
        v
    }
}

/// Literal context: 0 for the filter-type byte, else 1 + channel (byte index within pixel).
fn lit_ctx_map(png: &Png, split: bool) -> Vec<u8> {
    (0..png.stride)
        .map(|i| {
            if !split {
                0
            } else if i == 0 {
                0
            } else {
                1 + ((i - 1) % png.bpp) as u8
            }
        })
        .collect()
}

/// Sequence streams of one unit (a DEFLATE block, or the whole file).
#[derive(Default)]
struct Seqs {
    lits: Vec<Vec<u8>>, // per literal context
    ll: Vec<u8>,
    ml: Vec<u8>, // 0..=28 deflate length code, 29 = end of unit (literals only)
    of: Vec<u8>,
    extra: BitWriter, // ll, ml and of extra bits, interleaved in sequence order
    out_len: usize,
}

fn build_seqs(toks: &[Tok], start_pos: usize, ctx: &[u8], nctx: usize) -> Seqs {
    let mut s = Seqs { lits: vec![Vec::new(); nctx], ..Seqs::default() };
    let stride = ctx.len();
    let mut pos = start_pos;
    let mut run = 0u32;
    for t in toks {
        match *t {
            Tok::Lit(v) => {
                s.lits[ctx[pos % stride] as usize].push(v);
                pos += 1;
                run += 1;
            }
            Tok::Match { len, dist } => {
                let (t, n, e) = hybrid(run);
                s.ll.push(t);
                s.extra.put(n, e);
                let (t, n, e) = len_code(len);
                s.ml.push(t);
                s.extra.put(n, e);
                let (t, n, e) = dist_code(dist);
                s.of.push(t);
                s.extra.put(n, e);
                pos += len as usize;
                run = 0;
            }
        }
    }
    let (t, n, e) = hybrid(run);
    s.ll.push(t);
    s.extra.put(n, e);
    s.ml.push(29);
    s.out_len = pos - start_pos;
    s
}

/// Execute decoded sequences into `out[start..]` (the pivco-side LZ77 stage).
#[allow(clippy::too_many_arguments)]
fn execute(
    lits: &[Vec<u8>],
    ll: &[u8],
    ml: &[u8],
    of: &[u8],
    extra: &[u8],
    ctx: &[u8],
    out: &mut [u8],
    start: usize,
) -> usize {
    let mut br = BitReader { b: extra, pos: 0 };
    let mut lp = vec![0usize; lits.len()];
    let stride = ctx.len();
    let mut pos = start;
    let mut oi = 0;
    let single = lits.len() == 1;
    for i in 0..ml.len() {
        let run = unhybrid(ll[i], &mut br) as usize;
        if single {
            out[pos..pos + run].copy_from_slice(&lits[0][lp[0]..lp[0] + run]);
            lp[0] += run;
            pos += run;
        } else {
            let mut c = pos % stride;
            for _ in 0..run {
                let k = ctx[c] as usize;
                out[pos] = lits[k][lp[k]];
                lp[k] += 1;
                pos += 1;
                c += 1;
                if c == stride {
                    c = 0;
                }
            }
        }
        let m = ml[i];
        if m == 29 {
            break;
        }
        let len = (LBASE[m as usize] as u32 + br.read(u32::from(LEXT[m as usize]))) as usize;
        let d = of[oi] as usize;
        oi += 1;
        let dist = (DBASE[d] as u32 + br.read(u32::from(DEXT[d]))) as usize;
        let from = pos - dist;
        if dist >= len {
            out.copy_within(from..from + len, pos);
        } else {
            for k in 0..len {
                out[pos + k] = out[from + k];
            }
        }
        pos += len;
    }
    pos - start
}


/// Slack bytes past the end of every buffer the fast executor reads or writes.
const SLACK: usize = 64;

/// Execute decoded sequences with wide copies. Every input buffer and `out` must carry
/// `SLACK` readable/writable bytes past their logical end.
#[allow(clippy::too_many_arguments)]
fn execute_fast(
    lits: &[Vec<u8>],
    ll: &[u8],
    ml: &[u8],
    of: &[u8],
    extra: &[u8],
    ctx: &[u8],
    out: &mut [u8],
    start: usize,
) -> usize {
    debug_assert!(extra.len() >= 8);
    // SAFETY: the callers pad every buffer by SLACK bytes; offsets are validated by the
    // round-trip check in main before any timing run.
    unsafe {
        let ep = extra.as_ptr();
        let mut bitpos = 0usize;
        let mut read = |n: u32| -> usize {
            let w = core::ptr::read_unaligned(ep.add(bitpos >> 3).cast::<u64>());
            let v = (w >> (bitpos & 7)) & ((1u64 << n) - 1);
            bitpos += n as usize;
            v as usize
        };
        let o = out.as_mut_ptr();
        let mut pos = start;
        let stride = ctx.len();
        let single = lits.len() == 1;
        let mut lp0 = lits[0].as_ptr();
        let mut lps: Vec<*const u8> = lits.iter().map(|l| l.as_ptr()).collect();
        let mut oi = 0usize;
        for i in 0..ml.len() {
            let t = *ll.get_unchecked(i);
            let run = if t < 16 {
                t as usize
            } else {
                let t = u32::from(t) - 16;
                let n = t / 2 + 4;
                (((2 | (t & 1)) as usize) << (n - 1)) | read(n - 1)
            };
            if single {
                let mut k = 0;
                while k < run {
                    core::ptr::copy_nonoverlapping(lp0.add(k), o.add(pos + k), 16);
                    k += 16;
                }
                lp0 = lp0.add(run);
            } else {
                let mut c = pos % stride;
                for k in 0..run {
                    let ci = *ctx.get_unchecked(c) as usize;
                    let lp = lps.get_unchecked_mut(ci);
                    *o.add(pos + k) = **lp;
                    *lp = lp.add(1);
                    c += 1;
                    if c == stride {
                        c = 0;
                    }
                }
            }
            pos += run;
            let m = *ml.get_unchecked(i) as usize;
            if m == 29 {
                break;
            }
            let len = *LBASE.get_unchecked(m) as usize + read(u32::from(*LEXT.get_unchecked(m)));
            let d = *of.get_unchecked(oi) as usize;
            oi += 1;
            let dist = *DBASE.get_unchecked(d) as usize + read(u32::from(*DEXT.get_unchecked(d)));
            let src = o.add(pos - dist);
            let dst = o.add(pos);
            if dist >= 32 {
                let mut k = 0;
                while k < len {
                    core::ptr::copy_nonoverlapping(src.add(k), dst.add(k), 32);
                    k += 32;
                }
            } else if dist >= 16 && len <= 16 {
                core::ptr::copy_nonoverlapping(src, dst, 16);
            } else {
                // Overlapping short-period copy: build one period of >= 32 bytes, then copy
                // 16-byte chunks from that far back.
                let period = dist * 32usize.div_ceil(dist);
                let head = len.min(period);
                for k in 0..head {
                    *dst.add(k) = *src.add(k);
                }
                let mut k = head;
                while k < len {
                    core::ptr::copy_nonoverlapping(dst.add(k - period), dst.add(k), 16);
                    k += 16;
                }
            }
            pos += len;
        }
        pos - start
    }
}

// ---------------------------------------------------------------- pivco coding of a unit

enum Coded {
    Pivco(Vec<u8>),
    Const(u8, usize),
    Empty,
}
impl Coded {
    fn size(&self) -> usize {
        match self {
            // Drop the container's 24-byte header: a host format carries length and options.
            Self::Pivco(b) => b.len() - 24,
            Self::Const(..) => 2,
            Self::Empty => 0,
        }
    }
    fn len(&self) -> usize {
        match self {
            Self::Pivco(b) => pivco::decompressed_len(b).expect("len"),
            Self::Const(_, n) => *n,
            Self::Empty => 0,
        }
    }
}

fn code(enc: &mut ByteEncoder, s: &[u8], opts: ByteOptions) -> Coded {
    if s.is_empty() {
        return Coded::Empty;
    }
    if s.iter().all(|&x| x == s[0]) {
        return Coded::Const(s[0], s.len());
    }
    let mut out = Vec::new();
    enc.compress_into(s, opts, &mut out).expect("pivco");
    Coded::Pivco(out)
}

fn decode(dec: &mut ByteDecoder, c: &Coded, out: &mut Vec<u8>) {
    let n = c.len();
    out.resize(n + SLACK, 0);
    out.truncate(n);
    match c {
        Coded::Pivco(b) => {
            dec.decompress_into(b, out).expect("pivco decode");
        }
        Coded::Const(v, _) => out.fill(*v),
        Coded::Empty => {}
    }
}

struct CodedUnit {
    lits: Vec<Coded>,
    ll: Coded,
    ml: Coded,
    of: Coded,
    extra: Vec<u8>,
    out_len: usize,
}
impl CodedUnit {
    fn size(&self) -> usize {
        // + 3 bytes per stream for its length in a host format.
        self.lits.iter().map(|c| c.size() + 3).sum::<usize>()
            + self.ll.size()
            + self.ml.size()
            + self.of.size()
            + self.extra.len()
            - 8
            + 12
    }
}

fn code_unit(enc: &mut ByteEncoder, s: &Seqs, opts: ByteOptions) -> CodedUnit {
    CodedUnit {
        lits: s.lits.iter().map(|l| code(enc, l, opts)).collect(),
        ll: code(enc, &s.ll, opts),
        ml: code(enc, &s.ml, opts),
        of: code(enc, &s.of, opts),
        extra: {
            let mut e = s.extra.bytes.clone();
            e.extend_from_slice(&[0u8; 8]);
            e
        },
        out_len: s.out_len,
    }
}

struct Scratch {
    lits: Vec<Vec<u8>>,
    ll: Vec<u8>,
    ml: Vec<u8>,
    of: Vec<u8>,
}

/// Entropy decode only (pivco), returns symbols decoded.
fn decode_unit_streams(dec: &mut ByteDecoder, u: &CodedUnit, sc: &mut Scratch) -> usize {
    sc.lits.resize_with(u.lits.len(), Vec::new);
    let mut n = 0;
    for (c, o) in u.lits.iter().zip(sc.lits.iter_mut()) {
        decode(dec, c, o);
        n += o.len();
    }
    decode(dec, &u.ll, &mut sc.ll);
    decode(dec, &u.ml, &mut sc.ml);
    decode(dec, &u.of, &mut sc.of);
    n + sc.ll.len() + sc.ml.len() + sc.of.len()
}

fn best_of<F: FnMut()>(mut f: F) -> f64 {
    let mut best = f64::INFINITY;
    let start = Instant::now();
    let mut reps = 0;
    while reps < 7 || (start.elapsed().as_secs_f64() < 0.5 && reps < 300) {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64() * 1e9);
        reps += 1;
    }
    best
}

// ---------------------------------------------------------------- pvst dump

fn put_str(o: &mut Vec<u8>, s: &str) {
    o.extend_from_slice(&(s.len() as u32).to_le_bytes());
    o.extend_from_slice(s.as_bytes());
}
fn put_stream(o: &mut Vec<u8>, name: &str, kind: u8, len: u64, data: &[u8]) {
    put_str(o, name);
    o.push(kind);
    o.extend_from_slice(&len.to_le_bytes());
    o.extend_from_slice(data);
}

fn write_pvst(path: &str, units: &[(String, u64, &Seqs)]) {
    let mut o = b"PVST0001".to_vec();
    o.extend_from_slice(&(units.len() as u32).to_le_bytes());
    for (name, native, s) in units {
        put_str(&mut o, name);
        o.extend_from_slice(&native.to_le_bytes());
        o.extend_from_slice(&((s.lits.len() + 4) as u32).to_le_bytes());
        for (i, l) in s.lits.iter().enumerate() {
            put_stream(&mut o, &format!("lit:c{i}"), 0, l.len() as u64, l);
        }
        put_stream(&mut o, "ll", 0, s.ll.len() as u64, &s.ll);
        put_stream(&mut o, "ml", 0, s.ml.len() as u64, &s.ml);
        put_stream(&mut o, "of", 0, s.of.len() as u64, &s.of);
        put_stream(&mut o, "raw:extra", 1, s.extra.nbits, &s.extra.bytes);
    }
    std::fs::write(path, o).expect("write pvst");
}

// ---------------------------------------------------------------- main

fn main() {
    let mut args = std::env::args().skip(1);
    let mut files = Vec::new();
    let mut pvst_dir = None;
    let mut json_path = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--pvst-dir" => pvst_dir = Some(args.next().expect("dir")),
            "--json" => json_path = Some(args.next().expect("path")),
            _ => files.push(a),
        }
    }
    let mut json = String::new();
    println!(
        "{:<22} {:<16} {:>10} {:>10} {:>7} {:>9} {:>9} {:>9} {:>8}",
        "file", "variant", "deflate_B", "size_B", "ratio", "enc_MB/s", "entdecMB/s", "e2e_MB/s", "vs_libdf"
    );
    for f in &files {
        let short = std::path::Path::new(f)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let bytes = std::fs::read(f).expect("read png");
        let png = parse_png(&bytes);
        let (blocks, filtered) = inflate_tokens(&png.zlib);
        assert_eq!(filtered.len(), png.stride * png.height, "{f}: filtered size");
        let deflate_bytes = png.zlib.len() - 6; // minus zlib header and adler32
        let header_bytes: usize = blocks.iter().map(|b| b.header_bits).sum::<usize>() / 8;
        let n_lits: usize = blocks
            .iter()
            .flat_map(|b| &b.toks)
            .filter(|t| matches!(t, Tok::Lit(_)))
            .count();
        let n_matches: usize = blocks.iter().map(|b| b.toks.len()).sum::<usize>() - n_lits;
        let kinds: Vec<u32> = blocks.iter().map(|b| b.kind).collect();
        eprintln!(
            "{short}: {}x{} bpp {} filtered {} B, deflate {} B in {} blocks (types {:?}), \
             headers {} B, {} literals, {} matches",
            png.width,
            png.height,
            png.bpp,
            filtered.len(),
            deflate_bytes,
            blocks.len(),
            {
                let mut k = kinds.clone();
                k.dedup();
                k
            },
            header_bytes,
            n_lits,
            n_matches
        );

        // ---- native references: full inflate of the IDAT zlib stream
        let mut libdf = libdeflater::Decompressor::new();
        let mut buf = vec![0u8; filtered.len()];
        let n = libdf.zlib_decompress(&png.zlib, &mut buf).expect("libdeflate");
        assert_eq!(&buf[..n], &filtered[..]);
        let libdeflate_ns = best_of(|| {
            libdf.zlib_decompress(&png.zlib, &mut buf).expect("libdeflate");
            std::hint::black_box(&buf);
        });
        let zlibrs_ns = best_of(|| {
            let mut d = flate2::Decompress::new(true);
            d.decompress(&png.zlib, &mut buf, flate2::FlushDecompress::Finish)
                .expect("zlib-rs");
            std::hint::black_box(&buf);
        });
        let mut comp = libdeflater::Compressor::new(libdeflater::CompressionLvl::new(9).expect("lvl"));
        let mut cbuf = vec![0u8; comp.zlib_compress_bound(filtered.len())];
        let l9 = comp.zlib_compress(&filtered, &mut cbuf).expect("compress");
        let libdeflate_enc9_ns = best_of(|| {
            comp.zlib_compress(&filtered, &mut cbuf).expect("compress");
        });
        let mb = |ns: f64| filtered.len() as f64 / ns * 1e3;
        println!(
            "{:<22} {:<16} {:>10} {:>10} {:>7.3} {:>9.0} {:>9} {:>9.0} {:>8}",
            short, "native libdeflate", deflate_bytes, deflate_bytes, 1.0, f64::NAN, "-", mb(libdeflate_ns), "1.00x"
        );
        println!(
            "{:<22} {:<16} {:>10} {:>10} {:>7.3} {:>9.0} {:>9} {:>9.0} {:>8.2}",
            short, "native zlib-rs", deflate_bytes, deflate_bytes, 1.0, f64::NAN, "-", mb(zlibrs_ns), libdeflate_ns / zlibrs_ns
        );
        println!(
            "{:<22} {:<16} {:>10} {:>10} {:>7.3} {:>9.0}  (re-deflate libdeflate L9, LZ+Huffman)",
            short, "libdeflate -9", deflate_bytes, l9 - 6, (l9 - 6) as f64 / deflate_bytes as f64, mb(libdeflate_enc9_ns)
        );
        let _ = writeln!(
            json,
            "{{\"file\":\"{short}\",\"variant\":\"native\",\"filtered_bytes\":{},\"deflate_bytes\":{deflate_bytes},\"huffman_header_bytes\":{header_bytes},\"literals\":{n_lits},\"matches\":{n_matches},\"libdeflate_dec_ns\":{libdeflate_ns:.0},\"zlibrs_dec_ns\":{zlibrs_ns:.0},\"libdeflate_l9_bytes\":{},\"libdeflate_l9_enc_ns\":{libdeflate_enc9_ns:.0}}}",
            filtered.len(),
            l9 - 6
        );

        // ---- pivco variants
        for split in [false, true] {
            let ctx = lit_ctx_map(&png, split);
            let nctx = if split { png.bpp + 1 } else { 1 };
            // Units: per DEFLATE block (keeps the original block structure) and whole file.
            let mut per_block = Vec::new();
            let mut pos = 0;
            for b in &blocks {
                let s = build_seqs(&b.toks, pos, &ctx, nctx);
                pos += s.out_len;
                per_block.push((b.bits.div_ceil(8) as u64, s));
            }
            let all_toks: Vec<Tok> = blocks.iter().flat_map(|b| b.toks.iter().copied()).collect();
            let whole = build_seqs(&all_toks, 0, &ctx, nctx);
            if let Some(dir) = &pvst_dir {
                let tag = if split { "chan" } else { "plain" };
                let units: Vec<(String, u64, &Seqs)> = per_block
                    .iter()
                    .enumerate()
                    .map(|(i, (n, s))| (format!("block{i}"), *n, s))
                    .collect();
                write_pvst(&format!("{dir}/{short}.{tag}.pvst"), &units);
            }
            for (unit_label, units) in [
                ("blk", per_block.iter().map(|(_, s)| s).collect::<Vec<_>>()),
                ("file", vec![&whole]),
            ] {
                for mode in ["ph", "pha"] {
                    let opts = if mode == "ph" { ByteOptions::ph() } else { ByteOptions::pha() };
                    let mut enc = ByteEncoder::new();
                    let coded: Vec<CodedUnit> = units.iter().map(|s| code_unit(&mut enc, s, opts)).collect();
                    let size: usize = coded.iter().map(CodedUnit::size).sum();
                    let enc_ns = best_of(|| {
                        for s in &units {
                            std::hint::black_box(code_unit(&mut enc, s, opts));
                        }
                    });
                    let mut dec = ByteDecoder::new();
                    let mut sc = Scratch { lits: Vec::new(), ll: Vec::new(), ml: Vec::new(), of: Vec::new() };
                    let mut out = vec![0u8; filtered.len()];
                    // correctness
                    let mut p = 0;
                    for u in &coded {
                        decode_unit_streams(&mut dec, u, &mut sc);
                        let n = execute(&sc.lits, &sc.ll, &sc.ml, &sc.of, &u.extra, &ctx, &mut out, p);
                        assert_eq!(n, u.out_len);
                        p += n;
                    }
                    assert_eq!(out, filtered, "{short}: pivco round trip");
                    let mut nsyms = 0;
                    let ent_ns = best_of(|| {
                        nsyms = 0;
                        for u in &coded {
                            nsyms += decode_unit_streams(&mut dec, u, &mut sc);
                        }
                    });
                    let mut fout = vec![0u8; filtered.len() + SLACK];
                    let run_fast = |dec: &mut ByteDecoder, sc: &mut Scratch, fout: &mut Vec<u8>| {
                        let mut p = 0;
                        for u in &coded {
                            decode_unit_streams(dec, u, sc);
                            for l in sc.lits.iter_mut() {
                                let n = l.len();
                                l.resize(n + SLACK, 0);
                                l.truncate(n);
                            }
                            p += execute_fast(&sc.lits, &sc.ll, &sc.ml, &sc.of, &u.extra, &ctx, fout, p);
                        }
                        p
                    };
                    assert_eq!(run_fast(&mut dec, &mut sc, &mut fout), filtered.len());
                    assert_eq!(&fout[..filtered.len()], &filtered[..], "{short}: fast executor");
                    let e2e_ns = best_of(|| {
                        run_fast(&mut dec, &mut sc, &mut fout);
                        std::hint::black_box(&fout);
                    });
                    // LZ execution alone, streams already decoded (only meaningful per file).
                    let lz_ns = if coded.len() == 1 {
                        best_of(|| {
                            execute_fast(&sc.lits, &sc.ll, &sc.ml, &sc.of, &coded[0].extra, &ctx, &mut fout, 0);
                            std::hint::black_box(&fout);
                        })
                    } else {
                        f64::NAN
                    };
                    let variant = format!("{}/{}/{}", if split { "chan" } else { "plain" }, unit_label, mode);
                    println!(
                        "{:<22} {:<16} {:>10} {:>10} {:>7.3} {:>9.0} {:>9.0} {:>9.0} {:>7.2}x",
                        short,
                        variant,
                        deflate_bytes,
                        size,
                        size as f64 / deflate_bytes as f64,
                        mb(enc_ns),
                        mb(ent_ns),
                        mb(e2e_ns),
                        libdeflate_ns / e2e_ns
                    );
                    let _ = writeln!(
                        json,
                        "{{\"file\":\"{short}\",\"variant\":\"{variant}\",\"filtered_bytes\":{},\"deflate_bytes\":{deflate_bytes},\"pivco_bytes\":{size},\"symbols\":{nsyms},\"enc_ns\":{enc_ns:.0},\"entropy_dec_ns\":{ent_ns:.0},\"e2e_dec_ns\":{e2e_ns:.0},\"lz_exec_ns\":{lz_ns:.0},\"libdeflate_dec_ns\":{libdeflate_ns:.0}}}",
                        filtered.len()
                    );
                }
            }
        }

        // ---- no LZ at all: pivco straight on the filtered bytes, split by channel.
        for mode in ["ph", "pha"] {
            let opts = if mode == "ph" { ByteOptions::ph() } else { ByteOptions::pha() };
            let ctx = lit_ctx_map(&png, true);
            let mut planes = vec![Vec::new(); png.bpp + 1];
            for (i, &v) in filtered.iter().enumerate() {
                planes[ctx[i % png.stride] as usize].push(v);
            }
            let mut enc = ByteEncoder::new();
            let coded: Vec<Coded> = planes.iter().map(|p| code(&mut enc, p, opts)).collect();
            let size: usize = coded.iter().map(|c| c.size() + 3).sum();
            let enc_ns = best_of(|| {
                for p in &planes {
                    std::hint::black_box(code(&mut enc, p, opts));
                }
            });
            let mut dec = ByteDecoder::new();
            let mut outs: Vec<Vec<u8>> = vec![Vec::new(); planes.len()];
            let ent_ns = best_of(|| {
                for (c, o) in coded.iter().zip(outs.iter_mut()) {
                    decode(&mut dec, c, o);
                }
            });
            assert!(outs.iter().zip(&planes).all(|(a, b)| a == b));
            let variant = format!("noLZ-planes/{mode}");
            println!(
                "{:<22} {:<16} {:>10} {:>10} {:>7.3} {:>9.0} {:>9.0} {:>9} {:>7.2}x",
                short,
                variant,
                deflate_bytes,
                size,
                size as f64 / deflate_bytes as f64,
                mb(enc_ns),
                mb(ent_ns),
                "-",
                libdeflate_ns / ent_ns
            );
            let _ = writeln!(
                json,
                "{{\"file\":\"{short}\",\"variant\":\"{variant}\",\"filtered_bytes\":{},\"deflate_bytes\":{deflate_bytes},\"pivco_bytes\":{size},\"enc_ns\":{enc_ns:.0},\"entropy_dec_ns\":{ent_ns:.0},\"libdeflate_dec_ns\":{libdeflate_ns:.0}}}",
                filtered.len()
            );
        }
    }
    if let Some(p) = json_path {
        std::fs::write(p, json).expect("write json");
    }
}
