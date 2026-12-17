//! Re-code `.pvst` symbol-stream dumps with pivco and report size, encode and decode speed.
//!
//! Usage: pivco-eval [--mode ph|pha|both] [--reps N] [--json out.jsonl] FILE.pvst...

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::time::Instant;

use pivco::ByteDecoder;
use pivco::ByteEncoder;
use pivco::ByteOptions;

struct Stream {
    name: String,
    kind: u8,
    len: u64,
    data: Vec<u8>,
}

struct Unit {
    #[allow(dead_code)]
    name: String,
    native_bytes: u64,
    streams: Vec<Stream>,
}

fn rd_u32(b: &[u8], p: &mut usize) -> u32 {
    let v = u32::from_le_bytes(b[*p..*p + 4].try_into().expect("u32"));
    *p += 4;
    v
}
fn rd_u64(b: &[u8], p: &mut usize) -> u64 {
    let v = u64::from_le_bytes(b[*p..*p + 8].try_into().expect("u64"));
    *p += 8;
    v
}
fn rd_str(b: &[u8], p: &mut usize) -> String {
    let n = rd_u32(b, p) as usize;
    let s = String::from_utf8_lossy(&b[*p..*p + n]).into_owned();
    *p += n;
    s
}

fn read_pvst(path: &str) -> Vec<Unit> {
    let b = std::fs::read(path).expect("read pvst");
    assert_eq!(&b[..8], b"PVST0001", "bad magic in {path}");
    let mut p = 8;
    let nu = rd_u32(&b, &mut p);
    let mut units = Vec::with_capacity(nu as usize);
    for _ in 0..nu {
        let name = rd_str(&b, &mut p);
        let native_bytes = rd_u64(&b, &mut p);
        let ns = rd_u32(&b, &mut p);
        let mut streams = Vec::with_capacity(ns as usize);
        for _ in 0..ns {
            let sname = rd_str(&b, &mut p);
            let kind = b[p];
            p += 1;
            let len = rd_u64(&b, &mut p);
            let nbytes = if kind == 0 { len as usize } else { len.div_ceil(8) as usize };
            let data = b[p..p + nbytes].to_vec();
            p += nbytes;
            streams.push(Stream { name: sname, kind, len, data });
        }
        units.push(Unit { name, native_bytes, streams });
    }
    assert_eq!(p, b.len(), "trailing bytes in {path}");
    units
}

/// One independently coded symbol payload.
struct Payload {
    syms: Vec<u8>,
}

/// A strategy's output: payloads to entropy-code, raw bits stored as-is, side-info bytes.
struct Plan {
    payloads: Vec<Payload>,
    raw_bits: u64,
    side_bytes: u64,
}

fn varint_len(mut v: u64) -> u64 {
    let mut n = 1;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

fn hist(data: &[u8], h: &mut [u64; 256]) {
    for &s in data {
        h[s as usize] += 1;
    }
}

fn entropy_bits(h: &[u64; 256]) -> f64 {
    let n: u64 = h.iter().sum();
    if n == 0 {
        return 0.0;
    }
    let nf = n as f64;
    h.iter()
        .filter(|&&c| c > 0)
        .map(|&c| c as f64 * (nf / c as f64).log2())
        .sum()
}

/// Cluster stream names (over the whole file) into at most `k` groups by histogram similarity:
/// farthest-first seeding, then Lloyd iterations minimising coded bits under each centroid.
fn cluster_names(units: &[Unit], k: usize) -> HashMap<String, usize> {
    let mut hists: BTreeMap<&str, [u64; 256]> = BTreeMap::new();
    for u in units {
        for s in u.streams.iter().filter(|s| s.kind == 0) {
            hist(&s.data, hists.entry(&s.name).or_insert([0; 256]));
        }
    }
    let names: Vec<&str> = hists.keys().copied().collect();
    let hs: Vec<[u64; 256]> = names.iter().map(|n| hists[n]).collect();
    let n = names.len();
    if n <= k {
        return names.iter().enumerate().map(|(i, s)| ((*s).to_owned(), i)).collect();
    }
    // Cost of coding histogram h with the (smoothed) distribution of centroid c.
    let cost = |h: &[u64; 256], c: &[u64; 256]| -> f64 {
        let tot: f64 = c.iter().map(|&x| x as f64 + 0.01).sum();
        h.iter()
            .zip(c.iter())
            .filter(|(hv, _)| **hv > 0)
            .map(|(&hv, &cv)| hv as f64 * (tot / (cv as f64 + 0.01)).log2())
            .sum()
    };
    let self_cost: Vec<f64> = hs.iter().map(entropy_bits).collect();
    // Seed with the heaviest stream, then farthest-first by excess bits.
    let heaviest = (0..n)
        .max_by_key(|&i| hs[i].iter().sum::<u64>())
        .expect("nonempty");
    let mut cents: Vec<[u64; 256]> = vec![hs[heaviest]];
    while cents.len() < k {
        let far = (0..n)
            .map(|i| {
                let best = cents
                    .iter()
                    .map(|c| cost(&hs[i], c))
                    .fold(f64::INFINITY, f64::min);
                (i, best - self_cost[i])
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .expect("nonempty");
        if far.1 <= 1.0 {
            break;
        }
        cents.push(hs[far.0]);
    }
    let mut assign = vec![0usize; n];
    for _ in 0..8 {
        for i in 0..n {
            assign[i] = (0..cents.len())
                .min_by(|&a, &b| cost(&hs[i], &cents[a]).total_cmp(&cost(&hs[i], &cents[b])))
                .expect("nonempty");
        }
        let mut new = vec![[0u64; 256]; cents.len()];
        for i in 0..n {
            for s in 0..256 {
                new[assign[i]][s] += hs[i][s];
            }
        }
        for (c, nc) in cents.iter_mut().zip(new) {
            if nc.iter().sum::<u64>() > 0 {
                *c = nc;
            }
        }
    }
    names
        .iter()
        .zip(assign)
        .map(|(s, a)| ((*s).to_owned(), a))
        .collect()
}

#[derive(Clone, Copy)]
enum Strategy {
    /// One payload per (unit, stream).
    PerUnit,
    /// Streams with the same name concatenated over every unit of the file.
    PerFile,
    /// Per unit, streams merged into `k` file-wide clusters.
    ClusterUnit(usize),
    /// Clusters concatenated over the whole file.
    ClusterFile(usize),
    /// All symbols of a unit in one stream (pure order-0 baseline).
    SingleUnit,
    /// Streams with the same name concatenated over runs of `n` consecutive units.
    PerGroup(usize),
}

impl Strategy {
    fn label(self) -> String {
        match self {
            Self::PerUnit => "ctx/unit".into(),
            Self::PerFile => "ctx/file".into(),
            Self::ClusterUnit(k) => format!("k{k}/unit"),
            Self::ClusterFile(k) => format!("k{k}/file"),
            Self::SingleUnit => "one/unit".into(),
            Self::PerGroup(n) => format!("ctx/g{n}"),
        }
    }
}

fn plan(units: &[Unit], strat: Strategy) -> Plan {
    let mut raw_bits = 0u64;
    let mut side_bytes = 0u64;
    for u in units {
        for s in u.streams.iter().filter(|s| s.kind == 1) {
            raw_bits += s.len;
        }
    }
    let group_of: Box<dyn Fn(&str) -> usize> = match strat {
        Strategy::ClusterUnit(k) | Strategy::ClusterFile(k) => {
            let m = cluster_names(units, k);
            Box::new(move |n: &str| m[n])
        }
        Strategy::SingleUnit => Box::new(|_| 0),
        Strategy::PerUnit | Strategy::PerFile | Strategy::PerGroup(_) => {
            let mut ids: HashMap<String, usize> = HashMap::new();
            for u in units {
                for s in &u.streams {
                    let l = ids.len();
                    ids.entry(s.name.clone()).or_insert(l);
                }
            }
            Box::new(move |n: &str| ids[n])
        }
    };
    let per_file = matches!(strat, Strategy::PerFile | Strategy::ClusterFile(_) | Strategy::PerGroup(_));
    let mut file_groups: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    let mut payloads = Vec::new();
    let group_n = if let Strategy::PerGroup(n) = strat { n } else { 0 };
    for (ui, u) in units.iter().enumerate() {
        if group_n > 0 && ui % group_n == 0 {
            for (_, syms) in std::mem::take(&mut file_groups) {
                payloads.push(Payload { syms });
            }
        }
        let mut groups: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
        let mut members: BTreeMap<usize, usize> = BTreeMap::new();
        for s in u.streams.iter().filter(|s| s.kind == 0 && s.len > 0) {
            let g = group_of(&s.name);
            let target = if per_file { file_groups.entry(g).or_default() } else { groups.entry(g).or_default() };
            target.extend_from_slice(&s.data);
            *members.entry(g).or_default() += 1;
            // Every member stream of a group needs its length (decoder splits the group).
            side_bytes += varint_len(s.len);
        }
        // Groups that hold a single member get their length for free from the payload.
        side_bytes -= members.values().filter(|&&m| m == 1).count() as u64;
        for (_, syms) in groups {
            payloads.push(Payload { syms });
        }
    }
    for (_, syms) in file_groups {
        payloads.push(Payload { syms });
    }
    Plan { payloads, raw_bits, side_bytes }
}

/// How a payload is stored.
enum Coded {
    Pivco(Vec<u8>),
    /// Symbol-extended: `8 / width` symbols packed per byte, then pivco.
    PivcoPacked { width: u32, bytes: Vec<u8> },
    /// Every symbol equal.
    Const(u8),
    /// Fixed-width bit packing, used when it beats pivco (tiny streams).
    Packed { width: u32, bytes: Vec<u8> },
}

impl Coded {
    fn size(&self, lean: bool) -> u64 {
        match self {
            // Lean: drop the 24-byte container header a host format would carry once.
            Self::Pivco(b) => b.len() as u64 - if lean { 24 } else { 0 },
            Self::PivcoPacked { bytes, .. } => bytes.len() as u64 + 1 - if lean { 24 } else { 0 },
            Self::Const(_) => 1,
            Self::Packed { bytes, .. } => bytes.len() as u64 + 1,
        }
    }
}

fn pack(syms: &[u8]) -> (u32, Vec<u8>) {
    let max = syms.iter().copied().max().unwrap_or(0);
    let width = 8 - max.leading_zeros();
    let mut out = vec![0u8; (syms.len() * width as usize).div_ceil(8) + 8];
    let mut bit = 0usize;
    for &s in syms {
        let v = u16::from(s) << (bit % 8);
        out[bit / 8] |= v as u8;
        out[bit / 8 + 1] |= (v >> 8) as u8;
        bit += width as usize;
    }
    out.truncate((syms.len() * width as usize).div_ceil(8));
    (width, out)
}

fn unpack(width: u32, bytes: &[u8], out: &mut [u8]) {
    let mask = (1u16 << width) - 1;
    let mut bit = 0usize;
    for o in out.iter_mut() {
        let i = bit / 8;
        let lo = u16::from(bytes[i]);
        let hi = u16::from(*bytes.get(i + 1).unwrap_or(&0));
        *o = (((lo | (hi << 8)) >> (bit % 8)) & mask) as u8;
        bit += width as usize;
    }
}

thread_local! {
    static TMP: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn pack_auto() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("PIVCO_PACK_AUTO").is_ok())
}

/// Expand `8 / width` symbols per byte, via a 256-entry table of expanded byte groups.
fn unpack_ext(width: u32, packed: &[u8], out: &mut [u8]) {
    let per = 8 / width as usize;
    let mask = (1u8 << width) - 1;
    let mut table = [[0u8; 8]; 256];
    for (b, t) in table.iter_mut().enumerate() {
        for i in 0..per {
            t[i] = ((b as u8) >> (i as u32 * width)) & mask;
        }
    }
    let full = out.len() / per;
    match per {
        8 => {
            for i in 0..full {
                out[i * 8..i * 8 + 8].copy_from_slice(&table[packed[i] as usize]);
            }
        }
        4 => {
            for i in 0..full {
                out[i * 4..i * 4 + 4].copy_from_slice(&table[packed[i] as usize][..4]);
            }
        }
        _ => {
            for i in 0..full {
                out[i * 2..i * 2 + 2].copy_from_slice(&table[packed[i] as usize][..2]);
            }
        }
    }
    let rem = out.len() - full * per;
    if rem > 0 {
        out[full * per..].copy_from_slice(&table[packed[full] as usize][..rem]);
    }
}

fn encode_all(enc: &mut ByteEncoder, plan: &Plan, opts: ByteOptions) -> Vec<Coded> {
    plan.payloads
        .iter()
        .map(|p| {
            let s = &p.syms;
            if s.iter().all(|&x| x == s[0]) {
                return Coded::Const(s[0]);
            }
            let mut out = Vec::new();
            enc.compress_into(s, opts, &mut out).expect("pivco encode");
            if pack_auto() {
                let max = s.iter().copied().max().unwrap_or(0);
                let width = match max {
                    0..=1 => 1,
                    2..=3 => 2,
                    4..=15 => 4,
                    _ => 8,
                };
                if width < 8 {
                    let per = 8 / width as usize;
                    let mut packed = vec![0u8; s.len().div_ceil(per)];
                    for (i, &b) in s.iter().enumerate() {
                        packed[i / per] |= b << ((i % per) as u32 * width);
                    }
                    let mut pout = Vec::new();
                    enc.compress_into(&packed, opts, &mut pout).expect("pivco encode");
                    if pout.len() + 1 < out.len() {
                        return Coded::PivcoPacked { width, bytes: pout };
                    }
                }
            }
            let (width, bytes) = pack(s);
            if bytes.len() + 1 < out.len() - 24 {
                Coded::Packed { width, bytes }
            } else {
                Coded::Pivco(out)
            }
        })
        .collect()
}

fn decode_all(dec: &mut ByteDecoder, plan: &Plan, coded: &[Coded], out: &mut [Vec<u8>]) {
    for ((c, o), p) in coded.iter().zip(out.iter_mut()).zip(&plan.payloads) {
        match c {
            Coded::Pivco(b) => {
                dec.decompress_into(b, o).expect("pivco decode");
            }
            Coded::PivcoPacked { width, bytes } => {
                let n = p.syms.len();
                let per = 8 / *width as usize;
                let plen = n.div_ceil(per);
                TMP.with_borrow_mut(|tmp| {
                    tmp.resize(plen, 0);
                    dec.decompress_into(bytes, tmp).expect("pivco decode");
                    unpack_ext(*width, tmp, &mut o[..n]);
                });
            }
            Coded::Const(v) => o[..p.syms.len()].fill(*v),
            Coded::Packed { width, bytes } => unpack(*width, bytes, &mut o[..p.syms.len()]),
        }
    }
}

fn best_of<F: FnMut()>(min_reps: usize, mut f: F) -> f64 {
    let mut best = f64::INFINITY;
    let start = Instant::now();
    let mut reps = 0;
    while reps < min_reps || (start.elapsed().as_secs_f64() < 0.3 && reps < 200) {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64() * 1e9);
        reps += 1;
    }
    best
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut files = Vec::new();
    let mut modes = vec!["ph", "pha"];
    let mut reps = 5;
    let mut json_path = None;
    let mut strategies: Option<Vec<Strategy>> = None;
    let mut pack_binary = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--mode" => {
                modes = match args.next().expect("mode").as_str() {
                    "ph" => vec!["ph"],
                    "pha" => vec!["pha"],
                    _ => vec!["ph", "pha"],
                }
            }
            "--pack-binary" => pack_binary = true,
            "--reps" => reps = args.next().expect("reps").parse().expect("reps"),
            "--json" => json_path = Some(args.next().expect("json path")),
            "--strategies" => {
                strategies = Some(
                    args.next()
                        .expect("strategies")
                        .split(',')
                        .map(|s| match s {
                            "ctx-unit" => Strategy::PerUnit,
                            "ctx-file" => Strategy::PerFile,
                            "one-unit" => Strategy::SingleUnit,
                            s if s.starts_with('g') => Strategy::PerGroup(s[1..].parse().expect("g")),
                            s if s.starts_with('k') && s.ends_with("-file") => {
                                Strategy::ClusterFile(s[1..s.len() - 5].parse().expect("k"))
                            }
                            s if s.starts_with('k') => {
                                Strategy::ClusterUnit(s[1..s.len() - 5].parse().expect("k"))
                            }
                            _ => panic!("unknown strategy {s}"),
                        })
                        .collect(),
                );
            }
            _ => files.push(a),
        }
    }
    let strategies = strategies.unwrap_or_else(|| {
        vec![
            Strategy::SingleUnit,
            Strategy::PerUnit,
            Strategy::PerFile,
            Strategy::ClusterUnit(8),
            Strategy::ClusterUnit(32),
            Strategy::ClusterFile(32),
        ]
    });
    let mut json = String::new();
    println!(
        "{:<34} {:<10} {:<4} {:>11} {:>11} {:>8} {:>9} {:>9} {:>9} {:>8}",
        "file", "strategy", "mode", "native_B", "pivco_B", "ratio", "H0_B", "encMsym/s", "decMsym/s", "dec_us"
    );
    for f in &files {
        let mut units = read_pvst(f);
        // Original symbol count (bins for binary streams), for throughput.
        let orig_syms: u64 = units
            .iter()
            .flat_map(|u| &u.streams)
            .filter(|s| s.kind == 0)
            .map(|s| s.len)
            .sum();
        if pack_binary {
            for u in &mut units {
                for s in u.streams.iter_mut().filter(|s| s.kind == 0) {
                    // Symbol extension: pack k symbols of a small alphabet into one byte
                    // (k = 8 for binary, 4 for <= 4 symbols, 2 for <= 16).
                    let max = s.data.iter().copied().max().unwrap_or(0);
                    let width = match max {
                        0..=1 => 1,
                        2..=3 => 2,
                        4..=15 => 4,
                        _ => 8,
                    };
                    if width < 8 {
                        let per = 8 / width;
                        let mut packed = vec![0u8; s.data.len().div_ceil(per)];
                        for (i, &b) in s.data.iter().enumerate() {
                            packed[i / per] |= b << ((i % per) * width);
                        }
                        s.len = packed.len() as u64;
                        s.data = packed;
                        s.name.push_str(&format!("#w{width}"));
                    }
                }
            }
        }
        let native: u64 = units.iter().map(|u| u.native_bytes).sum();
        let short = std::path::Path::new(f)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        for &strat in &strategies {
            let plan = plan(&units, strat);
            let nsyms: u64 = plan.payloads.iter().map(|p| p.syms.len() as u64).sum();
            // Static order-0 entropy of the payloads (no table cost): what an ideal static coder
            // with this stream split could reach.
            let h0_bits: f64 = plan
                .payloads
                .iter()
                .map(|p| {
                    let mut h = [0u64; 256];
                    hist(&p.syms, &mut h);
                    entropy_bits(&h)
                })
                .sum();
            let h0_bytes = h0_bits / 8.0 + plan.raw_bits as f64 / 8.0 + plan.side_bytes as f64;
            for &mode in &modes {
                let mut opts = if mode == "ph" { ByteOptions::ph() } else { ByteOptions::pha() };
                if let Ok(bs) = std::env::var("PIVCO_BS") {
                    opts = opts.with_block_size(bs.parse().expect("PIVCO_BS"));
                }
                if let Ok(sb) = std::env::var("PIVCO_SEG") {
                    opts = opts.with_segment_blocks(sb.parse().expect("PIVCO_SEG"));
                }
                if let Ok(j) = std::env::var("PIVCO_JOINT") {
                    opts = opts.with_joint_effort(match j.as_str() {
                        "fast" => pivco::JointEffort::Fast,
                        "auto" => pivco::JointEffort::Auto,
                        "exact" => pivco::JointEffort::Exact,
                        _ => pivco::JointEffort::Plain,
                    });
                }
                let mut enc = ByteEncoder::new();
                let coded = encode_all(&mut enc, &plan, opts);
                let enc_ns = best_of(reps, || {
                    let c = encode_all(&mut enc, &plan, opts);
                    std::hint::black_box(&c);
                });
                if std::env::var("PIVCO_DEBUG").is_ok() {
                    // Excess over static entropy, bucketed by payload length.
                    let mut b: BTreeMap<u32, (usize, u64, f64, u64)> = BTreeMap::new();
                    for (c, p) in coded.iter().zip(&plan.payloads) {
                        let mut h = [0u64; 256];
                        hist(&p.syms, &mut h);
                        let distinct = h.iter().filter(|&&x| x > 0).count();
                        let e = b.entry(64 - (p.syms.len() as u64).leading_zeros()).or_default();
                        e.0 += 1;
                        e.1 += c.size(true);
                        e.2 += entropy_bits(&h) / 8.0;
                        e.3 += distinct as u64;
                    }
                    for (k, (n, sz, h0, d)) in b {
                        eprintln!("len<2^{k:<2} payloads {n:>5} pivco {sz:>9} H0 {h0:>10.0} excess {:>8.0} avg_distinct {:.1}", sz as f64 - h0, d as f64 / n as f64);
                    }
                }
                let mut dec = ByteDecoder::new();
                let mut outs: Vec<Vec<u8>> =
                    plan.payloads.iter().map(|p| vec![0u8; p.syms.len()]).collect();
                decode_all(&mut dec, &plan, &coded, &mut outs);
                for (o, p) in outs.iter().zip(&plan.payloads) {
                    assert_eq!(o, &p.syms, "round trip mismatch");
                }
                let dec_ns = best_of(reps, || {
                    decode_all(&mut dec, &plan, &coded, &mut outs);
                    std::hint::black_box(&outs);
                });
                let size_full: u64 = coded.iter().map(|c| c.size(false)).sum::<u64>()
                    + plan.raw_bits.div_ceil(8)
                    + plan.side_bytes;
                let size_lean: u64 = coded.iter().map(|c| c.size(true)).sum::<u64>()
                    + plan.raw_bits.div_ceil(8)
                    + plan.side_bytes;
                let n_pivco = coded.iter().filter(|c| matches!(c, Coded::Pivco(_) | Coded::PivcoPacked { .. })).count();
                println!(
                    "{:<34} {:<10} {:<4} {:>11} {:>11} {:>8.3} {:>9.0} {:>9.0} {:>9.0} {:>8.1}",
                    short,
                    strat.label(),
                    mode,
                    native,
                    size_lean,
                    size_lean as f64 / native as f64,
                    h0_bytes,
                    orig_syms as f64 / enc_ns * 1e3,
                    orig_syms as f64 / dec_ns * 1e3,
                    dec_ns / 1e3
                );
                let _ = writeln!(
                    json,
                    "{{\"file\":\"{f}\",\"strategy\":\"{}\",\"mode\":\"{mode}\",\"units\":{},\"payloads\":{},\"pivco_payloads\":{n_pivco},\"symbols\":{nsyms},\"orig_symbols\":{orig_syms},\"pack_binary\":{pack_binary},\"raw_bits\":{},\"side_bytes\":{},\"native_bytes\":{native},\"pivco_bytes_full\":{size_full},\"pivco_bytes_lean\":{size_lean},\"h0_bytes\":{h0_bytes:.1},\"enc_ns\":{enc_ns:.0},\"dec_ns\":{dec_ns:.0}}}",
                    strat.label(),
                    units.len(),
                    plan.payloads.len(),
                    plan.raw_bits,
                    plan.side_bytes
                );
            }
        }
    }
    if let Some(p) = json_path {
        std::fs::write(p, json).expect("write json");
    }
}
