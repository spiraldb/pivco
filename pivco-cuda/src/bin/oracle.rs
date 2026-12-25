// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Actual-stream byte oracle with cached host framing and resident CUDA graph timing.
//! Usage: oracle INPUT NEW_RUN_DIR [ph|pha|mixed] [BLOCK] [ROUNDS] [REPEATS] [--sweep] [--paired]
use pivco_cuda::candidates;
use pivco_cuda::{CudaDecoder, Kernel};
use serde_json::{Value, json};
use std::{env, fs, path::Path, process::Command, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Stream {
    wire: Vec<u8>,
    hash: String,
    work: pivco::gpu::cost::Work,
    paired: Option<Paired>,
    screen: Vec<f64>,
    replay: Vec<f64>,
}

struct Paired {
    features: std::collections::BTreeMap<&'static str, u64>,
    cpu_screen: Vec<f64>,
    cpu_replay: Vec<f64>,
}

struct Preset {
    name: String,
    stream: usize,
    encode: Vec<f64>,
}

fn sha256(path: &Path) -> Result<String> {
    let output = Command::new("sha256sum").arg("--").arg(path).output()?;
    if !output.status.success() {
        return Err("sha256sum failed".into());
    }
    let text = String::from_utf8(output.stdout)?;
    let hash = text.split_whitespace().next().ok_or("missing SHA-256")?;
    if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("invalid SHA-256 output".into());
    }
    Ok(hash.into())
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n.is_multiple_of(2) {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    } else {
        sorted[n / 2]
    }
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    fs::write(path, serde_json::to_vec_pretty(value)?)?;
    Ok(())
}

fn rows(presets: &[Preset], streams: &[Stream], source: &str, family: &str, n: usize) -> Value {
    Value::Array(presets.iter().map(|preset| {
        let stream = &streams[preset.stream];
        let canonical = &presets.iter().find(|p| p.stream == preset.stream).expect("canonical preset").name;
        let work = stream.work;
        json!({
            "name": preset.name, "mode": family, "input_sha256": source,
            "stream_sha256": stream.hash, "bytes": stream.wire.len(), "raw_bytes": n,
            "alias": if canonical == &preset.name { None } else { Some(canonical) },
            "stream_file": format!("stream-{}.bin", preset.stream),
            "screen_ns": stream.screen, "replay_ns": stream.replay, "encode_ns": preset.encode,
            "paired": stream.paired.as_ref().map(|p| json!({
                "features": p.features, "cpu_screen_ns": p.cpu_screen, "cpu_replay_ns": p.cpu_replay
            })),
            "work": {"launches": work.launches, "read_bytes": work.read_bytes,
                "write_bytes": work.write_bytes, "scan_values": work.scan_values,
                "lookup_values": work.lookup_values, "entropy_bytes": work.entropy_bytes,
                "copy_values": work.copy_values,
                "vertical_values": work.vertical_values,
                "merge_values": work.merge_values,
                "third_level_values": work.third_level_values,
                "deeper_values": work.deeper_values}
        })
    }).collect())
}

fn freeze(presets: &[Preset], streams: &[Stream], source: &str) -> Value {
    let floor = streams.iter().map(|s| s.wire.len()).min().expect("streams");
    let mut tiers = serde_json::Map::new();
    for tier in [0usize, 1, 5, 10, 20, 50] {
        let limit = floor.saturating_add(floor / 100 * tier + floor % 100 * tier / 100);
        let (index, best) = streams
            .iter()
            .enumerate()
            .filter(|(_, s)| s.wire.len() <= limit)
            .min_by(|(_, a), (_, b)| {
                median(&a.screen)
                    .total_cmp(&median(&b.screen))
                    .then(a.wire.len().cmp(&b.wire.len()))
                    .then(a.hash.cmp(&b.hash))
            })
            .expect("smallest stream is eligible");
        let name = &presets
            .iter()
            .find(|p| p.stream == index)
            .expect("preset")
            .name;
        tiers.insert(
            tier.to_string(),
            json!({"name": name, "stream_sha256": best.hash, "limit": limit}),
        );
    }
    let mut groups = serde_json::Map::new();
    groups.insert(source.into(), Value::Object(tiers));
    Value::Object(groups)
}

fn main() -> Result<()> {
    let mut args: Vec<_> = env::args().collect();
    let paired = args.last().is_some_and(|arg| arg == "--paired");
    if paired {
        args.pop();
    }
    let sweep = args.last().is_some_and(|arg| arg == "--sweep");
    if sweep {
        args.pop();
    }
    if args.get(1).is_some_and(|a| a == "--help" || a == "-h") {
        println!(
            "oracle INPUT NEW_RUN_DIR [ph|pha|mixed] [BLOCK=32768] [ROUNDS=8] [REPEATS=20] [--sweep] [--paired]"
        );
        return Ok(());
    }
    if !(3..=7).contains(&args.len()) {
        return Err(
            "usage: oracle INPUT NEW_RUN_DIR [ph|pha|mixed] [BLOCK] [ROUNDS] [REPEATS] [--sweep] [--paired]"
                .into(),
        );
    }
    let input = Path::new(&args[1]);
    let out = Path::new(&args[2]);
    let family = args.get(3).map_or("pha", String::as_str);
    let block: usize = args.get(4).map_or("32768", String::as_str).parse()?;
    let rounds: usize = args.get(5).map_or("8", String::as_str).parse()?;
    let repeats: u32 = args.get(6).map_or("20", String::as_str).parse()?;
    if rounds < 4 || !rounds.is_multiple_of(2) || repeats == 0 || !(1..=32768).contains(&block) {
        return Err(
            "need an even round count >=4, positive repeats, and block in 1..=32768".into(),
        );
    }
    if !matches!(family, "ph" | "pha" | "mixed") {
        return Err("family must be ph, pha or mixed".into());
    }
    let source = sha256(input)?;
    let data = fs::read(input)?;
    if data.is_empty() {
        return Err("input is empty".into());
    }
    let binary = env::current_exe()?;
    let binary_hash = sha256(&binary)?;
    unsafe extern "C" {
        fn pivco_cuda_uuid(uuid: *mut u8) -> i32;
    }
    let mut uuid = [0_u8; 16];
    // SAFETY: the device helper writes exactly 16 bytes on success.
    if unsafe { pivco_cuda_uuid(uuid.as_mut_ptr()) } != 0 || uuid == [0; 16] {
        return Err("cannot identify active CUDA device".into());
    }
    let device = Command::new("nvidia-smi")
        .args([
            "--query-gpu=uuid,name,driver_version",
            "--format=csv,noheader",
        ])
        .output()?;
    if !device.status.success() {
        return Err("cannot identify CUDA device".into());
    }
    let gpu = String::from_utf8(device.stdout)?.trim().to_owned();
    if gpu.is_empty() {
        return Err("no GPU reported by nvidia-smi".into());
    }
    let cpu = if paired {
        Some(
            fs::read_to_string("/proc/cpuinfo")?
                .lines()
                .filter(|line| {
                    line.starts_with("model name")
                        || line.starts_with("CPU part")
                        || line.starts_with("CPU implementer")
                })
                .map(str::trim)
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>()
                .join(", "),
        )
    } else {
        None
    };
    if cpu.as_deref() == Some("") {
        return Err("cannot identify CPU for paired measurement".into());
    }
    fs::create_dir(out)?;
    write_json(
        &out.join("identity.json"),
        &json!({
            "paired_cpu": cpu, "schema": 2, "boundary": "gpu-resident-graph", "codec": "pivco-bytes",
            "framing": "cached-host-plan", "kernel": "specialized", "family": family,
            "device_uuid": uuid, "raw_bytes": data.len(),
            "gpu": gpu, "cuda_visible_devices": env::var("CUDA_VISIBLE_DEVICES").ok(),
            "binary_sha256": binary_hash, "input_sha256": source,
            "rounds": rounds, "repeats": repeats, "block": block, "sweep": sweep,
            "encode_boundary": "cpu-whole-container", "work_profile": "byte-logical-v2"
        }),
    )?;
    let candidates = candidates::build(&data, family, block, sweep)?;
    let mut streams: Vec<Stream> = Vec::new();
    let mut presets = Vec::new();
    let mut workspace = pivco::DecodeWorkspace::empty();
    let mut decoded = vec![0u8; data.len()];
    for candidate in candidates {
        let name = &candidate.name;
        let mut encode = Vec::new();
        let now = Instant::now();
        let encoded = candidate.encode(&data)?;
        let wire = encoded.to_bytes()?;
        encode.push(now.elapsed().as_secs_f64() * 1e9);
        let now = Instant::now();
        let replay = candidate.encode(&data)?.to_bytes()?;
        encode.push(now.elapsed().as_secs_f64() * 1e9);
        if replay != wire {
            return Err("encoder replay changed stream bytes".into());
        }
        if pivco::decompress_bytes(&wire)? != data {
            return Err("CPU round-trip failed".into());
        }
        let index = if let Some(index) = streams.iter().position(|s| s.wire == wire) {
            index
        } else {
            let index = streams.len();
            let path = out.join(format!("stream-{index}.bin"));
            fs::write(&path, &wire)?;
            let mut gpu = CudaDecoder::new(encoded.as_view())?;
            for kernel in [Kernel::General, Kernel::Specialized] {
                gpu.decode_into(&mut decoded, kernel)?;
                if decoded != data {
                    return Err(format!("GPU round-trip failed for {name}").into());
                }
            }
            streams.push(Stream {
                wire,
                hash: sha256(&path)?,
                work: gpu.work(Kernel::Specialized),
                paired: if paired {
                    Some(Paired {
                        features: pivco_cuda::features(encoded.as_view())?,
                        cpu_screen: Vec::new(),
                        cpu_replay: Vec::new(),
                    })
                } else {
                    None
                },
                screen: Vec::new(),
                replay: Vec::new(),
            });
            index
        };
        presets.push(Preset {
            name: format!("{source}/{family}/{name}"),
            stream: index,
            encode,
        });
    }
    if sweep {
        eprintln!("{} unique streams, starting timing rounds", streams.len());
    }
    for round in 0..rounds {
        let count = streams.len();
        // Rotate and reverse the same pool. Selection never observes replay rounds.
        for slot in 0..count {
            let index = (round
                + if round.is_multiple_of(2) {
                    slot
                } else {
                    count - 1 - slot
                })
                % count;
            let stream = &mut streams[index];
            decoded.fill(0xa5);
            // A mixed sweep can contain over 100 presets. Keep one decoder
            // resident at a time. Setup and upload precede the CUDA events.
            let encoded = pivco::EncodedBytes::from_bytes(&stream.wire)?;
            if let Some(pair) = &mut stream.paired {
                let view = encoded.as_view();
                view.decode_into_with_workspace(&mut workspace, &mut decoded)?;
                decoded.fill(0xa5);
                let start = Instant::now();
                view.decode_into_with_workspace(&mut workspace, &mut decoded)?;
                let ns = start.elapsed().as_secs_f64() * 1e9;
                if ns <= 0.0 || decoded != data {
                    return Err("invalid CPU timing or timed output".into());
                }
                if round < rounds / 2 {
                    pair.cpu_screen.push(ns);
                } else {
                    pair.cpu_replay.push(ns);
                }
                decoded.fill(0xa5);
            }
            let mut gpu = CudaDecoder::new(encoded.as_view())?;
            let ns = gpu.time_device_graph(Kernel::Specialized, repeats, &mut decoded)? * 1e6;
            if !ns.is_finite() || ns <= 0.0 || decoded != data {
                return Err("invalid GPU timing or timed output".into());
            }
            if round < rounds / 2 {
                stream.screen.push(ns);
            } else {
                stream.replay.push(ns);
            }
        }
        if round + 1 == rounds / 2 {
            write_json(
                &out.join("frozen.json"),
                &freeze(&presets, &streams, &source),
            )?;
        }
    }
    if sha256(input)? != source || sha256(&binary)? != binary_hash {
        return Err("input or executable changed during measurement".into());
    }
    write_json(
        &out.join("rows.json"),
        &rows(&presets, &streams, &source, family, data.len()),
    )?;
    println!(
        "{} presets, {} unique streams; report with python3 tools/oracle/gpu.py {}",
        presets.len(),
        streams.len(),
        out.display()
    );
    Ok(())
}
