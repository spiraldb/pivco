//! Decode a .jxl with the instrumented jxl-oxide (single thread), record every entropy-coded
//! token, and write:
//!   <out>/<stem>.pvst       one unit per entropy-coded stream, one kind-0 stream per cluster
//!   <out>/<stem>.ctx.pvst   same, one kind-0 stream per raw (pre-clustering) context
//!   <out>/<stem>.rec        replay log for jxl-replay (headers + stream bytes + call sequence)
//!   <out>/<stem>.meta.json  per-spec / per-unit summary
//!
//! Usage: jxl-recorder <file.jxl> <out_dir> <stem>

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Write;

use jxl_coding::rec::{self, Recording, Spec, Stream};
use jxl_oxide::{JxlImage, JxlThreadPool};

struct PvStream {
    name: String,
    kind: u8,
    len: u64,
    data: Vec<u8>,
}

#[derive(Default)]
struct Unit {
    name: String,
    native_bytes: u64,
    streams: Vec<PvStream>,
    index: HashMap<String, usize>,
}

impl Unit {
    fn sym(&mut self, name: String, b: u8) {
        let i = *self.index.entry(name.clone()).or_insert_with(|| {
            self.streams.push(PvStream { name, kind: 0, len: 0, data: Vec::new() });
            self.streams.len() - 1
        });
        let s = &mut self.streams[i];
        s.data.push(b);
        s.len += 1;
    }
    fn bits(&mut self, name: &str, nbits: u32, v: u64) {
        let i = *self.index.entry(name.to_string()).or_insert_with(|| {
            self.streams.push(PvStream { name: name.to_string(), kind: 1, len: 0, data: Vec::new() });
            self.streams.len() - 1
        });
        let s = &mut self.streams[i];
        for k in 0..nbits as u64 {
            let pos = s.len + k;
            if pos % 8 == 0 {
                s.data.push(0);
            }
            *s.data.last_mut().unwrap() |= (((v >> k) & 1) as u8) << (pos % 8);
        }
        s.len += nbits as u64;
    }
}

fn write_pvst(path: &str, units: &[Unit]) -> std::io::Result<()> {
    let mut o = Vec::new();
    o.extend_from_slice(b"PVST0001");
    o.extend_from_slice(&(units.len() as u32).to_le_bytes());
    for u in units {
        o.extend_from_slice(&(u.name.len() as u32).to_le_bytes());
        o.extend_from_slice(u.name.as_bytes());
        o.extend_from_slice(&u.native_bytes.to_le_bytes());
        o.extend_from_slice(&(u.streams.len() as u32).to_le_bytes());
        for s in &u.streams {
            o.extend_from_slice(&(s.name.len() as u32).to_le_bytes());
            o.extend_from_slice(s.name.as_bytes());
            o.push(s.kind);
            o.extend_from_slice(&s.len.to_le_bytes());
            o.extend_from_slice(&s.data);
        }
    }
    std::fs::write(path, o)
}

struct W(Vec<u8>);
impl W {
    fn u8(&mut self, v: u8) {
        self.0.push(v)
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes())
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes())
    }
    fn bytes(&mut self, b: &[u8]) {
        self.u32(b.len() as u32);
        self.0.extend_from_slice(b)
    }
}

fn spec_label(s: &Spec) -> String {
    format!("{}#{}", s.role, s.role_idx)
}

/// Iterate the stream's tokens with their extra bits (LSB-first from the stream's extra buffer).
fn toks_with_bits(st: &Stream) -> Vec<(rec::Tok, u64)> {
    let mut pos = 0u64;
    st.toks
        .iter()
        .map(|t| {
            let mut v = 0u64;
            for k in 0..t.nbits as u64 {
                let p = pos + k;
                v |= (((st.extra[(p / 8) as usize] >> (p % 8)) & 1) as u64) << k;
            }
            pos += t.nbits as u64;
            (*t, v)
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (input, out_dir, stem) = (&args[1], &args[2], &args[3]);
    let data = std::fs::read(input).expect("read input");

    if std::env::var("JXL_REC").map(|v| v != "0").unwrap_or(true) {
        rec::start();
    }
    let image = JxlImage::builder()
        .pool(JxlThreadPool::none())
        .read(&data[..])
        .expect("jxl load");
    let nkf = image.num_loaded_keyframes();
    for kf in 0..nkf {
        image.render_frame(kf).expect("render");
    }
    let Some(recd) = rec::take() else {
        eprintln!("recording disabled (JXL_REC=0)");
        return;
    };
    let Recording { specs, streams, unknown_ctx_tokens } = recd;
    drop(image);

    // Drop exact duplicates (same start address and same call sequence) in case the decoder
    // re-reads a section.
    let mut seen: HashMap<(usize, u64, usize), usize> = HashMap::new();
    let mut dup = 0usize;
    let mut keep = Vec::new();
    for (i, s) in streams.iter().enumerate() {
        let key = (s.start_bit, s.end_bit as u64 - s.start_bit as u64, s.calls.len());
        if s.calls.is_empty() && s.toks.is_empty() {
            continue; // begin() without reads
        }
        if seen.insert(key, i).is_some() {
            dup += 1;
            continue;
        }
        keep.push(i);
    }

    // Context/cluster consistency check.
    let mut ctx_mismatch = 0u64;
    let mut units = Vec::new();
    let mut units_ctx = Vec::new();
    let mut per_spec_ordinal: HashMap<u32, u32> = HashMap::new();
    let mut tot = Totals::default();
    let mut unit_json = String::new();
    for &i in &keep {
        let st = &streams[i];
        let sp = &specs[st.spec as usize];
        let label = spec_label(sp);
        let ord = per_spec_ordinal.entry(st.spec).or_default();
        let uname = format!("{label}/{ord}");
        *ord += 1;
        let native_bytes = ((st.end_bit - st.start_bit) as u64).div_ceil(8);
        let mut u = Unit { name: uname.clone(), native_bytes, ..Default::default() };
        let mut uc = Unit { name: uname.clone(), native_bytes, ..Default::default() };
        let mut n = [0u64; 4];
        let mut esc = 0u64;
        for (t, bits) in toks_with_bits(st) {
            n[t.class as usize] += 1;
            if t.class != 2 && t.ctx < rec::NONE - 1 {
                let c = sp.clusters.get(t.ctx as usize).copied();
                if c != Some(t.cluster) {
                    ctx_mismatch += 1;
                }
            }
            if t.class == 3 {
                // implicit tokens of a single-symbol cluster: not present in the native bitstream
                // (count implied by channel size), kept out of the dumps
                continue;
            }
            let (cname, xname) = match t.class {
                1 => (format!("{label}:lz77:len"), format!("{label}:lz77:len")),
                2 => (format!("{label}:lz77:dist"), format!("{label}:lz77:dist")),
                _ => (
                    format!("{label}:cluster:{}", t.cluster),
                    if t.ctx == rec::NONE {
                        format!("{label}:ctx:unknown:c{}", t.cluster)
                    } else {
                        format!("{label}:ctx:{}", t.ctx)
                    },
                ),
            };
            for (unit, name) in [(&mut u, cname), (&mut uc, xname)] {
                if t.token >= 255 {
                    unit.sym(name, 255);
                    unit.bits("raw:tokesc", 16, (t.token - 255) as u64);
                } else {
                    unit.sym(name, t.token as u8);
                }
                if t.nbits > 0 {
                    unit.bits("raw:extra", t.nbits as u32, bits);
                }
            }
            if t.token >= 255 {
                esc += 1;
            }
        }
        tot.units += 1;
        tot.native_bytes += native_bytes;
        tot.tokens += n[0] + n[1] + n[2];
        tot.implicit += n[3];
        tot.lz_len += n[1];
        tot.lz_dist += n[2];
        tot.extra_bits += st.extra_bits;
        tot.calls += st.calls.len() as u64;
        tot.esc += esc;
        let _ = write!(
            unit_json,
            "{}    {{\"unit\": \"{}\", \"native_bytes\": {}, \"tokens\": {}, \"implicit_tokens\": {}, \"lz77_len\": {}, \"lz77_dist\": {}, \"extra_bits\": {}, \"calls\": {}, \"finalized\": {}}}",
            if unit_json.is_empty() { "" } else { ",\n" },
            uname, native_bytes, n[0] + n[1] + n[2], n[3], n[1], n[2], st.extra_bits, st.calls.len(), st.finalized
        );
        units.push(u);
        units_ctx.push(uc);
    }

    std::fs::create_dir_all(out_dir).unwrap();
    write_pvst(&format!("{out_dir}/{stem}.pvst"), &units).unwrap();
    write_pvst(&format!("{out_dir}/{stem}.ctx.pvst"), &units_ctx).unwrap();

    // Replay log.
    let used_specs: std::collections::BTreeSet<u32> = keep.iter().map(|&i| streams[i].spec).collect();
    let mut w = W(Vec::new());
    w.0.extend_from_slice(b"JXLREC02");
    w.u32(specs.len() as u32);
    let mut header_bytes = 0u64;
    let mut spec_json = String::new();
    for (si, sp) in specs.iter().enumerate() {
        let hdr_bits = (sp.end_bit - sp.start_bit) as u64;
        if used_specs.contains(&(si as u32)) {
            header_bytes += hdr_bits.div_ceil(8);
        }
        w.bytes(sp.role.as_bytes());
        w.u32(sp.role_idx);
        w.u32(sp.num_dist);
        w.u32((sp.start_bit % 8) as u32);
        w.u64(hdr_bits);
        w.bytes(&sp.bytes);
        w.u8(sp.use_prefix as u8);
        w.u32(sp.log_alpha);
        w.u32(sp.num_clusters);
        w.bytes(&sp.clusters);
        for &(a, b, c) in &sp.configs {
            w.u32(a);
            w.u32(b);
            w.u32(c);
        }
        match sp.lz77 {
            Some((ms, ml, (a, b, c))) => {
                w.u8(1);
                for v in [ms, ml, a, b, c] {
                    w.u32(v);
                }
            }
            None => w.u8(0),
        }
        if sp.use_prefix {
            for l in &sp.prefix_lens {
                w.bytes(l);
            }
        } else {
            for d in &sp.ans_dists {
                w.u32(d.len() as u32);
                for &v in d {
                    w.0.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let _ = write!(
            spec_json,
            "{}    {{\"spec\": \"{}\", \"used\": {}, \"num_dist\": {}, \"num_clusters\": {}, \"coder\": \"{}\", \"log_alpha_size\": {}, \"lz77\": {}, \"header_bits\": {}, \"hybrid_uint_configs\": {:?}}}",
            if spec_json.is_empty() { "" } else { ",\n" },
            spec_label(sp),
            used_specs.contains(&(si as u32)),
            sp.num_dist,
            sp.num_clusters,
            if sp.use_prefix { "prefix" } else { "ans" },
            sp.log_alpha,
            match sp.lz77 {
                Some((ms, ml, _)) => format!("{{\"min_symbol\": {ms}, \"min_length\": {ml}}}"),
                None => "null".into(),
            },
            hdr_bits,
            sp.configs.iter().map(|&(a, b, c)| [a, b, c]).collect::<Vec<_>>()
        );
    }
    w.u32(keep.len() as u32);
    for &i in &keep {
        let st = &streams[i];
        let sp = &specs[st.spec as usize];
        w.u32(st.spec);
        w.u8(st.began as u8);
        w.u8(st.finalized as u8);
        w.u32((st.start_bit % 8) as u32);
        w.u64((st.end_bit - st.start_bit) as u64);
        w.bytes(&st.bytes);
        w.u32(st.calls.len() as u32);
        for c in &st.calls {
            w.u8(c.kind);
            w.u8(c.cluster);
            w.u32(c.mult);
            w.u32(c.value);
        }
        let tb = toks_with_bits(st);
        w.u32(tb.len() as u32);
        let min_symbol = sp.lz77.map(|l| l.0).unwrap_or(0);
        for (t, bits) in tb {
            w.u8(t.cluster);
            w.u8(t.class);
            w.u32(if t.class == 1 { t.token + min_symbol } else { t.token });
            w.u8(t.nbits);
            w.u32(bits as u32);
        }
    }
    std::fs::write(format!("{out_dir}/{stem}.rec"), &w.0).unwrap();

    let mut f = std::fs::File::create(format!("{out_dir}/{stem}.meta.json")).unwrap();
    writeln!(
        f,
        "{{\n  \"file\": \"{}\",\n  \"file_bytes\": {},\n  \"keyframes\": {},\n  \"units\": {},\n  \"native_payload_bytes\": {},\n  \"header_bytes\": {},\n  \"tokens\": {},\n  \"implicit_tokens\": {},\n  \"lz77_len_tokens\": {},\n  \"lz77_dist_tokens\": {},\n  \"escaped_tokens_ge255\": {},\n  \"extra_bits\": {},\n  \"calls\": {},\n  \"duplicate_streams_dropped\": {},\n  \"unknown_ctx_tokens\": {},\n  \"ctx_cluster_mismatches\": {},\n  \"specs\": [\n{}\n  ],\n  \"unit_list\": [\n{}\n  ]\n}}",
        input, data.len(), nkf, tot.units, tot.native_bytes, header_bytes, tot.tokens, tot.implicit,
        tot.lz_len, tot.lz_dist, tot.esc, tot.extra_bits, tot.calls, dup, unknown_ctx_tokens,
        ctx_mismatch, spec_json, unit_json
    )
    .unwrap();
    eprintln!(
        "{stem}: file {} B, units {}, payload {} B, headers {} B, tokens {} (+{} implicit, lz77 {}/{}), extra bits {}, dup {}, unknown ctx {}, ctx/cluster mismatch {}",
        data.len(), tot.units, tot.native_bytes, header_bytes, tot.tokens, tot.implicit, tot.lz_len,
        tot.lz_dist, tot.extra_bits, dup, unknown_ctx_tokens, ctx_mismatch
    );
}

#[derive(Default)]
struct Totals {
    units: u64,
    native_bytes: u64,
    tokens: u64,
    implicit: u64,
    lz_len: u64,
    lz_dist: u64,
    extra_bits: u64,
    calls: u64,
    esc: u64,
}
