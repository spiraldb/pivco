//! Standalone timing driver: both codec versions use the same physical buffers.
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use pivco_base as base;
use pivco_head as head;

const MODES: [&str; 12] = [
    "ph",
    "pha",
    "pha-auto",
    "pha-exact",
    "ph-sampled",
    "pha-sampled",
    "shallow-d3",
    "shallow-d2",
    "shallow-d1",
    "shallow-d0",
    "op-ph",
    "op-pha",
];

macro_rules! options {
    ($p:ident, $mode:expr) => {
        match $mode {
            "ph" => $p::ByteOptions::ph(),
            "pha" => $p::ByteOptions::pha(),
            "pha-auto" => $p::ByteOptions::pha().with_joint_effort($p::JointEffort::Auto),
            "pha-exact" => $p::ByteOptions::pha().with_joint_effort($p::JointEffort::Exact),
            "op-ph" => $p::ByteOptions::op_ph(),
            "op-pha" => $p::ByteOptions::op_pha(),
            "ph-sampled" => $p::ByteOptions::ph().with_sampled_histograms(true),
            "pha-sampled" => $p::ByteOptions::pha().with_sampled_histograms(true),
            "shallow-d3" => $p::ByteOptions::ph()
                .with_sampled_histograms(true)
                .with_joint_effort($p::JointEffort::Shallow($p::ShallowDepth::D3)),
            "shallow-d2" => $p::ByteOptions::ph()
                .with_sampled_histograms(true)
                .with_joint_effort($p::JointEffort::Shallow($p::ShallowDepth::D2)),
            "shallow-d1" => $p::ByteOptions::ph()
                .with_sampled_histograms(true)
                .with_joint_effort($p::JointEffort::Shallow($p::ShallowDepth::D1)),
            "shallow-d0" => $p::ByteOptions::ph()
                .with_sampled_histograms(true)
                .with_joint_effort($p::JointEffort::Shallow($p::ShallowDepth::D0)),
            _ => unreachable!("unknown mode"),
        }
    };
}

struct AlignedBytes {
    storage: Vec<u8>,
    start: usize,
    len: usize,
}
impl AlignedBytes {
    fn new(len: usize) -> Self {
        let storage = vec![0u8; len + 8192];
        let start = storage.as_ptr().align_offset(4096);
        Self {
            storage,
            start,
            len,
        }
    }
    fn bytes(&self) -> &[u8] {
        &self.storage[self.start..self.start + self.len]
    }
    fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.storage[self.start..self.start + self.len]
    }
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().expect("integer environment option"))
}
fn selected(variable: &str, name: &str) -> bool {
    match std::env::var(variable) {
        Ok(v) => v.split(',').any(|x| x.trim() == name),
        Err(_) => true,
    }
}
fn batch<T: ?Sized>(iters: usize, state: &mut T, f: &mut impl FnMut(&mut T)) -> f64 {
    let start = Instant::now();
    for _ in 0..iters {
        f(state);
    }
    start.elapsed().as_nanos() as f64 / iters as f64
}
fn calibrate<T: ?Sized>(target: f64, state: &mut T, f: &mut impl FnMut(&mut T)) -> usize {
    let mut iters = 1;
    loop {
        let ns = batch(iters, state, f);
        if ns * iters as f64 >= target / 4.0 || iters >= 1 << 24 {
            return ((target / ns).ceil() as usize).max(1);
        }
        iters *= 2;
    }
}
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}
fn paired<T: ?Sized>(
    name: &str,
    mode: &str,
    op: &str,
    samples: usize,
    ms: usize,
    state: &mut T,
    mut b: impl FnMut(&mut T),
    mut h: impl FnMut(&mut T),
) -> (f64, f64) {
    let nb = calibrate(ms as f64 * 1e6, state, &mut b);
    let nh = calibrate(ms as f64 * 1e6, state, &mut h);
    let mut bt = Vec::new();
    let mut ht = Vec::new();
    for sample in 0..samples {
        let (bn, hn) = if sample % 2 == 0 {
            let bn = batch(nb, state, &mut b);
            (bn, batch(nh, state, &mut h))
        } else {
            let hn = batch(nh, state, &mut h);
            (batch(nb, state, &mut b), hn)
        };
        if std::env::var_os("PIVCO_PAIRED_RAW").is_some() {
            eprintln!("SAMPLE\t{name}\t{mode}\t{op}\t{sample}\t{bn:.2}\t{hn:.2}\t{nb}\t{nh}");
        }
        bt.push(bn);
        ht.push(hn);
    }
    (median(bt), median(ht))
}

fn main() {
    let directory = std::env::args().nth(1).expect("data directory");
    let mut files: Vec<_> = std::fs::read_dir(Path::new(&directory))
        .expect("list inputs")
        .map(|x| x.expect("input entry").path())
        .filter(|p| {
            p.is_file()
                && p.extension().is_none_or(|x| x != "tmp")
                && !p.file_name().unwrap().to_string_lossy().starts_with('.')
        })
        .collect();
    files.sort();
    let samples = env_usize("PIVCO_VS_C_SAMPLES", 9);
    let ms = env_usize("PIVCO_VS_C_BATCH_MS", 15);
    let cap = env_usize("PIVCO_BENCH_MAX_BYTES", 0);
    assert!(samples >= 3 && ms > 0);
    println!(
        "input\tmode\toperation\tbytes\tencoded_bytes\tbase_ns\thead_ns\tspeedup\tequal_bytes\twire_fnv64\tsamples\tbatch_ms\tsource_offset\toutput_offset"
    );
    let mut cases = 0;
    for path in files {
        let name = path
            .file_name()
            .unwrap()
            .to_str()
            .expect("UTF-8 input name");
        if !selected("PIVCO_VS_C_INPUTS", name) {
            continue;
        }
        let mut data = std::fs::read(&path).expect("read input");
        if cap > 0 {
            data.truncate(cap);
        }
        for mode in MODES {
            // Ordered policies have no C counterpart. Keep the existing default
            // ten-policy sweep and allow explicit local ordered-mode sweeps.
            if mode.starts_with("op-") && std::env::var_os("PIVCO_VS_C_MODES").is_none() {
                continue;
            }
            if !selected("PIVCO_VS_C_MODES", mode) {
                continue;
            }
            let bo = options!(base, mode);
            let ho = options!(head, mode);
            let wire = base::compress_bytes(&data, bo).expect("base fixture");
            let hw = head::compress_bytes(&data, ho).expect("head fixture");
            assert!(wire == hw, "encoded bytes differ: {name}/{mode}");
            drop(hw);
            let hash = wire.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, &x| {
                (h ^ u64::from(x)).wrapping_mul(0x0000_0100_0000_01B3)
            });
            let mut output = Vec::with_capacity(wire.len());
            let (bn, hn) = paired(
                name,
                mode,
                "encode",
                samples,
                ms,
                &mut output,
                |out| {
                    out.clear();
                    base::compress_bytes_into(black_box(&data), bo, out).unwrap();
                    black_box(out.as_slice());
                },
                |out| {
                    out.clear();
                    head::compress_bytes_into(black_box(&data), ho, out).unwrap();
                    black_box(out.as_slice());
                },
            );
            let source_offset = data.as_ptr() as usize % 4096;
            let output_offset = output.as_ptr() as usize % 4096;
            println!(
                "{name}\t{mode}\tencode\t{}\t{}\t{bn:.2}\t{hn:.2}\t{:.8}\ttrue\t{hash:016x}\t{samples}\t{ms}\t{source_offset}\t{output_offset}",
                data.len(),
                wire.len(),
                bn / hn
            );
            let mut source = AlignedBytes::new(wire.len());
            source.bytes_mut().copy_from_slice(&wire);
            let encoded = source.bytes();
            let mut output = AlignedBytes::new(data.len());
            let decoded = output.bytes_mut();
            assert_eq!(encoded.as_ptr() as usize % 4096, 0);
            assert_eq!(decoded.as_ptr() as usize % 4096, 0);
            assert_eq!(
                base::decompress_bytes_into(encoded, decoded).unwrap(),
                data.len()
            );
            assert!(decoded == data, "base decode: {name}/{mode}");
            assert_eq!(
                head::decompress_bytes_into(encoded, decoded).unwrap(),
                data.len()
            );
            assert!(decoded == data, "head decode: {name}/{mode}");
            let (bn, hn) = paired(
                name,
                mode,
                "decode",
                samples,
                ms,
                decoded,
                |out| {
                    base::decompress_bytes_into(black_box(encoded), out).unwrap();
                    black_box(out);
                },
                |out| {
                    head::decompress_bytes_into(black_box(encoded), out).unwrap();
                    black_box(out);
                },
            );
            assert!(decoded == data, "final decode: {name}/{mode}");
            println!(
                "{name}\t{mode}\tdecode\t{}\t{}\t{bn:.2}\t{hn:.2}\t{:.8}\ttrue\t{hash:016x}\t{samples}\t{ms}\t0\t0",
                data.len(),
                wire.len(),
                bn / hn
            );
            cases += 1;
        }
    }
    assert!(cases > 0, "no selected inputs/modes");
}
