//! Native JPEG XL entropy replay (jxl-oxide's jxl-coding, uninstrumented build).
//!
//! For every recorded entropy-coded stream: re-create the Decoder by parsing its header from the
//! recorded bytes, clone it (as jxl-oxide does per group), and replay the recorded sequence of
//! decoder calls (cluster, LZ77 distance multiplier), checking every returned value. No pixel
//! reconstruction is done. Also: native entropy *encode* replay (JXL ANS with alias-table reverse
//! map, or canonical prefix codes) of the recorded tokens + extra bits, checked bit-exact against
//! the original stream, and full single-threaded jxl-oxide decode time for context.
//!
//! Usage: jxl-replay <file.rec> <file.jxl> [runs]   -> one JSON object on stdout

use std::hint::black_box;
use std::time::Instant;

use jxl_bitstream::Bitstream;
use jxl_coding::{Decoder, RleToken};
use jxl_oxide::{JxlImage, JxlThreadPool};

struct R<'a>(&'a [u8]);
impl R<'_> {
    fn u8(&mut self) -> u8 {
        let v = self.0[0];
        self.0 = &self.0[1..];
        v
    }
    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.0[..4].try_into().unwrap());
        self.0 = &self.0[4..];
        v
    }
    fn u64(&mut self) -> u64 {
        let v = u64::from_le_bytes(self.0[..8].try_into().unwrap());
        self.0 = &self.0[8..];
        v
    }
    fn u16(&mut self) -> u16 {
        let v = u16::from_le_bytes(self.0[..2].try_into().unwrap());
        self.0 = &self.0[2..];
        v
    }
    fn bytes(&mut self) -> Vec<u8> {
        let n = self.u32() as usize;
        let v = self.0[..n].to_vec();
        self.0 = &self.0[n..];
        v
    }
}

struct Spec {
    role: String,
    num_dist: u32,
    bit_off: u32,
    hdr_bits: u64,
    bytes: Vec<u8>,
    use_prefix: bool,
    log_alpha: u32,
    ans_dists: Vec<Vec<u16>>,
    prefix_lens: Vec<Vec<u8>>,
}

#[derive(Clone, Copy)]
struct Call {
    kind: u8,
    cluster: u8,
    mult: u32,
    value: u32,
}

#[derive(Clone, Copy)]
struct Tok {
    cluster: u8,
    class: u8,
    token: u32,
    nbits: u8,
    bits: u32,
}

struct Stream {
    spec: u32,
    began: bool,
    finalized: bool,
    bit_off: u32,
    nbits: u64,
    bytes: Vec<u8>,
    calls: Vec<Call>,
    rle: bool,
    toks: Vec<Tok>,
}

fn parse_rec(buf: &[u8]) -> (Vec<Spec>, Vec<Stream>) {
    assert_eq!(&buf[..8], b"JXLREC02");
    let mut r = R(&buf[8..]);
    let nspecs = r.u32();
    let mut specs = Vec::new();
    for _ in 0..nspecs {
        let role = String::from_utf8(r.bytes()).unwrap();
        let role_idx = r.u32();
        let num_dist = r.u32();
        let bit_off = r.u32();
        let hdr_bits = r.u64();
        let bytes = r.bytes();
        let use_prefix = r.u8() != 0;
        let log_alpha = r.u32();
        let num_clusters = r.u32();
        let _clusters = r.bytes();
        for _ in 0..num_clusters * 3 {
            r.u32();
        }
        if r.u8() != 0 {
            for _ in 0..5 {
                r.u32();
            }
        }
        let mut ans_dists = Vec::new();
        let mut prefix_lens = Vec::new();
        for _ in 0..num_clusters {
            if use_prefix {
                prefix_lens.push(r.bytes());
            } else {
                let n = r.u32();
                ans_dists.push((0..n).map(|_| r.u16()).collect());
            }
        }
        specs.push(Spec {
            role: format!("{role}#{role_idx}"),
            num_dist,
            bit_off,
            hdr_bits,
            bytes,
            use_prefix,
            log_alpha,
            ans_dists,
            prefix_lens,
        });
    }
    let nstreams = r.u32();
    let mut streams = Vec::new();
    for _ in 0..nstreams {
        let spec = r.u32();
        let began = r.u8() != 0;
        let finalized = r.u8() != 0;
        let bit_off = r.u32();
        let nbits = r.u64();
        let bytes = r.bytes();
        let ncalls = r.u32();
        let calls: Vec<Call> = (0..ncalls)
            .map(|_| Call { kind: r.u8(), cluster: r.u8(), mult: r.u32(), value: r.u32() })
            .collect();
        let ntoks = r.u32();
        let toks = (0..ntoks)
            .map(|_| Tok { cluster: r.u8(), class: r.u8(), token: r.u32(), nbits: r.u8(), bits: r.u32() })
            .collect();
        let rle = calls.iter().any(|c| c.kind != 0);
        assert!(!rle || calls.iter().all(|c| c.kind != 0), "mixed RLE / non-RLE stream");
        streams.push(Stream { spec, began, finalized, bit_off, nbits, bytes, calls, rle, toks });
    }
    (specs, streams)
}

fn parse_spec(s: &Spec) -> Decoder {
    let mut bs = Bitstream::new(&s.bytes);
    bs.skip_bits(s.bit_off as usize).unwrap();
    let d = Decoder::parse(&mut bs, s.num_dist).expect("spec parse");
    assert_eq!(
        (bs.num_read_bits() - s.bit_off as usize) as u64,
        s.hdr_bits,
        "header bit count mismatch for {}",
        s.role
    );
    d
}

/// Replay one stream; returns number of value mismatches.
#[inline(never)]
fn replay_stream(dec: &Decoder, st: &Stream, check_end: bool) -> u64 {
    let mut bs = Bitstream::new(&st.bytes);
    bs.skip_bits(st.bit_off as usize).unwrap();
    let mut dec = dec.clone();
    if st.began {
        dec.begin(&mut bs).unwrap();
    }
    let mut bad = 0u64;
    if st.rle {
        let mut rle = dec.as_rle().expect("RLE stream on non-RLE decoder");
        for c in &st.calls {
            let (k, v) = match rle.read_varint_clustered(&mut bs, c.cluster) {
                Ok(RleToken::Value(v)) => (1u8, v),
                Ok(RleToken::Repeat(v)) => (2u8, v),
                Err(_) => (0, u32::MAX),
            };
            bad += (k != c.kind || v != c.value) as u64;
        }
    } else {
        for c in &st.calls {
            let v = dec
                .read_varint_with_multiplier_clustered(&mut bs, c.cluster, c.mult)
                .unwrap_or(u32::MAX);
            bad += (v != c.value) as u64;
        }
    }
    if check_end {
        let used = (bs.num_read_bits() - st.bit_off as usize) as u64;
        if used != st.nbits {
            eprintln!("stream end mismatch: used {used} bits, recorded {}", st.nbits);
            bad += 1;
        }
        if st.finalized && dec.finalize().is_err() {
            eprintln!("finalize failed");
            bad += 1;
        }
    }
    bad
}

// ---------------------------------------------------------------- native encode replay

struct BitW {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}
impl BitW {
    fn with_capacity(c: usize) -> Self {
        Self { out: Vec::with_capacity(c), acc: 0, n: 0 }
    }
    #[inline(always)]
    fn put(&mut self, nbits: u32, v: u64) {
        if nbits == 0 {
            return;
        }
        self.acc |= (v & ((1u64 << nbits) - 1)) << self.n;
        self.n += nbits;
        if self.n >= 32 {
            self.out.extend_from_slice(&(self.acc as u32).to_le_bytes());
            self.acc >>= 32;
            self.n -= 32;
        }
    }
    fn finish(mut self) -> (Vec<u8>, u64) {
        let total = self.out.len() as u64 * 8 + self.n as u64;
        while self.n > 0 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n = self.n.saturating_sub(8);
        }
        (self.out, total)
    }
}

/// Encoder tables for one ANS cluster: freq and reverse alias map (symbol, offset) -> slot.
struct AnsEnc {
    freq: Vec<u32>,
    rev_base: Vec<u32>, // start index into rev for each symbol
    rev: Vec<u16>,
}

/// Same alias-table construction as jxl-oxide's ans::Histogram::parse (ported from libjxl).
fn ans_enc_tables(dist: &[u16], log_alpha: u32) -> AnsEnc {
    let table_size = 1usize << log_alpha;
    let log_bucket_size = 12 - log_alpha;
    let bucket_size = 1u16 << log_bucket_size;
    let mut dist = dist.to_vec();
    dist.resize(table_size, 0);
    // (symbol, offset) for each of the 4096 slots
    let mut slot_sym = vec![0u16; 4096];
    let mut slot_off = vec![0u32; 4096];
    if let Some(single) = dist.iter().position(|&d| d == 1 << 12) {
        for idx in 0..4096 {
            slot_sym[idx] = single as u16;
            slot_off[idx] = idx as u32;
        }
    } else {
        let alphabet_size = dist.iter().rposition(|&d| d != 0).map(|p| p + 1).unwrap_or(0);
        #[derive(Clone, Copy)]
        struct WB {
            dist: u16,
            alias_symbol: u16,
            alias_offset: u16,
            alias_cutoff: u16,
        }
        let mut b: Vec<WB> = dist
            .iter()
            .enumerate()
            .map(|(i, &d)| WB {
                dist: d,
                alias_symbol: if i < alphabet_size { i as u16 } else { 0 },
                alias_offset: 0,
                alias_cutoff: d,
            })
            .collect();
        let mut under = Vec::new();
        let mut over = Vec::new();
        for (i, wb) in b.iter().enumerate() {
            match wb.dist.cmp(&bucket_size) {
                std::cmp::Ordering::Less => under.push(i),
                std::cmp::Ordering::Equal => {}
                std::cmp::Ordering::Greater => over.push(i),
            }
        }
        while let (Some(o), Some(u)) = (over.pop(), under.pop()) {
            let by = bucket_size - b[u].alias_cutoff;
            b[o].alias_cutoff -= by;
            b[u].alias_symbol = o as u16;
            b[u].alias_offset = b[o].alias_cutoff;
            match b[o].alias_cutoff.cmp(&bucket_size) {
                std::cmp::Ordering::Less => under.push(o),
                std::cmp::Ordering::Equal => {}
                std::cmp::Ordering::Greater => over.push(o),
            }
        }
        for idx in 0..4096usize {
            let i = idx >> log_bucket_size;
            let pos = (idx & (bucket_size as usize - 1)) as u16;
            let wb = b[i];
            let (cutoff, sym, aoff) = if wb.alias_cutoff == bucket_size {
                (0u16, i as u16, 0u16)
            } else {
                (wb.alias_cutoff, wb.alias_symbol, wb.alias_offset.wrapping_sub(wb.alias_cutoff))
            };
            // decoder: map_to_alias = pos >= cutoff (cutoff == 0 => always "alias" == itself)
            if wb.alias_cutoff == bucket_size {
                slot_sym[idx] = i as u16;
                slot_off[idx] = pos as u32;
            } else if pos >= cutoff {
                slot_sym[idx] = sym;
                slot_off[idx] = aoff.wrapping_add(pos) as u32;
            } else {
                slot_sym[idx] = i as u16;
                slot_off[idx] = pos as u32;
            }
        }
    }
    let freq: Vec<u32> = dist.iter().map(|&d| d as u32).collect();
    let mut rev_base = vec![0u32; table_size + 1];
    for s in 0..table_size {
        rev_base[s + 1] = rev_base[s] + freq[s];
    }
    let mut rev = vec![u16::MAX; rev_base[table_size] as usize];
    for idx in 0..4096 {
        let s = slot_sym[idx] as usize;
        let o = slot_off[idx];
        assert!(o < freq[s], "alias slot offset out of range");
        rev[(rev_base[s] + o) as usize] = idx as u16;
    }
    AnsEnc { freq, rev_base, rev }
}

/// Canonical prefix codes (bit-reversed for LSB-first output), as jxl-oxide/brotli assign them.
fn prefix_codes(lens: &[u8]) -> Vec<(u32, u32)> {
    let mut codes = vec![(0u32, 0u32); lens.len()];
    let maxlen = lens.iter().copied().max().unwrap_or(0) as u32;
    let mut code = 0u32;
    for l in 1..=maxlen {
        for (s, &sl) in lens.iter().enumerate() {
            if sl as u32 == l {
                codes[s] = (l, code.reverse_bits() >> (32 - l));
                code += 1;
            }
        }
        code <<= 1;
    }
    codes
}

enum Enc {
    Ans(Vec<AnsEnc>),
    Prefix(Vec<Vec<(u32, u32)>>),
}

#[inline(never)]
fn encode_stream(enc: &Enc, toks: &[Tok], renorm: &mut Vec<u32>) -> (Vec<u8>, u64) {
    let mut w = BitW::with_capacity(toks.len() / 2 + 16);
    match enc {
        Enc::Ans(tables) => {
            renorm.clear();
            renorm.resize(toks.len(), u32::MAX);
            let mut state: u32 = 0x130000;
            for (i, t) in toks.iter().enumerate().rev() {
                if t.class == 3 {
                    continue;
                }
                let tb = &tables[t.cluster as usize];
                let f = tb.freq[t.token as usize];
                if (state >> 20) >= f {
                    renorm[i] = state & 0xffff;
                    state >>= 16;
                }
                let slot = tb.rev[(tb.rev_base[t.token as usize] + state % f) as usize] as u32;
                state = ((state / f) << 12) + slot;
            }
            w.put(32, state as u64);
            for (i, t) in toks.iter().enumerate() {
                if t.class == 3 {
                    continue;
                }
                let r = renorm[i];
                if r != u32::MAX {
                    w.put(16, r as u64);
                }
                w.put(t.nbits as u32, t.bits as u64);
            }
        }
        Enc::Prefix(codes) => {
            for t in toks {
                if t.class == 3 {
                    continue;
                }
                let (l, c) = codes[t.cluster as usize][t.token as usize];
                w.put(l, c as u64);
                w.put(t.nbits as u32, t.bits as u64);
            }
        }
    }
    w.finish()
}

fn bits_equal(a: &[u8], a_off: u64, b: &[u8], n: u64) -> bool {
    (0..n).all(|i| {
        let p = a_off + i;
        ((a[(p / 8) as usize] >> (p % 8)) & 1) == ((b[(i / 8) as usize] >> (i % 8)) & 1)
    })
}

fn best<F: FnMut()>(runs: usize, mut f: F) -> u128 {
    let mut b = u128::MAX;
    for _ in 0..runs {
        let t = Instant::now();
        f();
        b = b.min(t.elapsed().as_nanos());
    }
    b
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let rec_path = &a[1];
    let jxl_path = &a[2];
    let runs: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(9);
    let full_runs: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(runs.max(5));

    let (specs, streams) = parse_rec(&std::fs::read(rec_path).unwrap());
    let decs: Vec<Decoder> = specs.iter().map(parse_spec).collect();

    // correctness pass
    let mut bad = 0u64;
    for st in &streams {
        let b = replay_stream(&decs[st.spec as usize], st, true);
        if b > 0 {
            eprintln!("stream of spec {} : {b} mismatches", specs[st.spec as usize].role);
        }
        bad += b;
    }

    let used: std::collections::BTreeSet<u32> = streams.iter().map(|s| s.spec).collect();
    let hdr_ns = best(runs, || {
        for &si in &used {
            black_box(parse_spec(&specs[si as usize]));
        }
    });
    let dec_ns = best(runs, || {
        let mut b = 0;
        for st in &streams {
            b += replay_stream(&decs[st.spec as usize], st, false);
        }
        black_box(b);
    });

    // encode replay
    let encs: Vec<Enc> = specs
        .iter()
        .map(|s| {
            if s.use_prefix {
                Enc::Prefix(s.prefix_lens.iter().map(|l| prefix_codes(l)).collect())
            } else {
                Enc::Ans(s.ans_dists.iter().map(|d| ans_enc_tables(d, s.log_alpha)).collect())
            }
        })
        .collect();
    let mut renorm = Vec::new();
    let mut enc_bits = 0u64;
    let mut enc_exact = 0usize;
    for st in &streams {
        let (out, nbits) = encode_stream(&encs[st.spec as usize], &st.toks, &mut renorm);
        enc_bits += nbits;
        if nbits == st.nbits && bits_equal(&st.bytes, st.bit_off as u64, &out, nbits) {
            enc_exact += 1;
        } else {
            eprintln!(
                "encode mismatch in {}: {} bits vs native {}",
                specs[st.spec as usize].role, nbits, st.nbits
            );
        }
    }
    let enc_ns = best(runs, || {
        for st in &streams {
            black_box(encode_stream(&encs[st.spec as usize], &st.toks, &mut renorm));
        }
    });

    // full decode, single thread
    let data = std::fs::read(jxl_path).unwrap();
    let full_ns = best(full_runs, || {
        let img = JxlImage::builder().pool(JxlThreadPool::none()).read(&data[..]).unwrap();
        for kf in 0..img.num_loaded_keyframes() {
            black_box(img.render_frame(kf).unwrap());
        }
    });

    let payload: u64 = streams.iter().map(|s| s.nbits.div_ceil(8)).sum();
    let header: u64 = used.iter().map(|&i| specs[i as usize].hdr_bits.div_ceil(8)).sum();
    let symbols: u64 = streams.iter().map(|s| s.toks.iter().filter(|t| t.class != 3).count() as u64).sum();
    let implicit: u64 = streams.iter().map(|s| s.toks.iter().filter(|t| t.class == 3).count() as u64).sum();
    let raw_bits: u64 = streams.iter().flat_map(|s| s.toks.iter()).map(|t| t.nbits as u64).sum();
    let calls: u64 = streams.iter().map(|s| s.calls.len() as u64).sum();
    let ans_units = streams.iter().filter(|s| !specs[s.spec as usize].use_prefix).count();
    let file = std::path::Path::new(jxl_path).file_name().unwrap().to_string_lossy();
    println!(
        "{{\"file\": \"{file}\", \"file_bytes\": {}, \"units\": {}, \"ans_units\": {ans_units}, \"native_payload_bytes\": {payload}, \"native_header_bytes\": {header}, \"symbols\": {symbols}, \"implicit_symbols\": {implicit}, \"raw_bits\": {raw_bits}, \"decoder_calls\": {calls}, \"replay_mismatches\": {bad}, \"native_entropy_decode_ns\": {dec_ns}, \"native_header_decode_ns\": {hdr_ns}, \"native_entropy_encode_ns\": {enc_ns}, \"encode_replay_bits\": {enc_bits}, \"encode_replay_bitexact_units\": {enc_exact}, \"full_decode_ns\": {full_ns}, \"decode_mtokens_per_s\": {:.1}, \"runs\": {runs}, \"full_runs\": {full_runs}}}",
        data.len(),
        streams.len(),
        symbols as f64 * 1e3 / dec_ns as f64
    );
}
