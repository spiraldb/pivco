// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `pivco` against the C `pivco-huffman` on real data: byte container encode and decode on real
//! files.
//!
//! CI measures one mode per input plus Auto encode on Mozilla and PH D3 view decode on
//! AdvEngineID. A matched pair compares flat layouts on Dickens. Local runs include every
//! mode and the C reference when available.

#![allow(clippy::unwrap_used)]

use std::fmt::Display;
use std::fmt::Formatter;

use divan::Bencher;
use divan::counter::BytesCount;
use pivco::EncodedBytes;
use pivco::PivcoTree;
use pivco::TreeOpcode;
use pivco::advanced::ByteOptions;
use pivco::advanced::JointEffort;
use pivco::advanced::ShallowDepth;
use pivco_bench::Input;
use pivco_bench::byte_inputs;

fn main() {
    divan::main();
}

#[derive(Clone, Copy)]
enum Mode {
    Ph,
    Pha,
    OpPh,
    OpPha,
    PhaAuto,
    PhaExact,
}

const ALL_MODES: [Mode; 6] = [
    Mode::Ph,
    Mode::Pha,
    Mode::OpPh,
    Mode::OpPha,
    Mode::PhaAuto,
    Mode::PhaExact,
];

#[cfg(all(pivco_c, not(codspeed)))]
const C_MODES: [Mode; 4] = [Mode::Ph, Mode::Pha, Mode::PhaAuto, Mode::PhaExact];

impl Display for Mode {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ph => write!(f, "ph"),
            Self::Pha => write!(f, "pha"),
            Self::OpPh => write!(f, "op-ph"),
            Self::OpPha => write!(f, "op-pha"),
            Self::PhaAuto => write!(f, "pha-auto"),
            Self::PhaExact => write!(f, "pha-exact"),
        }
    }
}

/// One input in one mode, named `<input>/<mode>` in reports.
#[derive(Clone, Copy)]
struct Case<T: 'static> {
    input: &'static Input<T>,
    mode: Mode,
}

impl<T> Display for Case<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.input.name, self.mode)
    }
}

fn cases<T>(inputs: &'static [Input<T>], modes: &[Mode]) -> Vec<Case<T>> {
    inputs
        .iter()
        .flat_map(|input| modes.iter().copied().map(move |mode| Case { input, mode }))
        .collect()
}

fn ci_input(name: &str) -> &'static Input<u8> {
    byte_inputs()
        .iter()
        .find(|i| i.name == name)
        .unwrap_or_else(|| panic!("missing CI input {name}; run scripts/fetch-bench-data.sh"))
}

fn byte_cases(encode: bool) -> Vec<Case<u8>> {
    let inputs = byte_inputs();
    if option_env!("PIVCO_BENCH_CI").is_none() {
        return cases(inputs, &ALL_MODES);
    }

    let mut selected = Vec::new();
    for (name, mode) in [
        ("silesia.mozilla", Mode::Ph),
        ("silesia.dickens", Mode::Pha),
        ("hits.IsRefresh.u8", Mode::Ph),
        ("hits.AdvEngineID.u8", Mode::Pha),
        ("hits.CounterID.u8", Mode::Pha),
    ] {
        let input = ci_input(name);
        selected.push(Case { input, mode });
        if encode && name == "silesia.mozilla" {
            selected.push(Case {
                input,
                mode: Mode::PhaAuto,
            });
        }
    }
    selected
}

#[cfg(all(pivco_c, not(codspeed)))]
fn c_byte_cases() -> Vec<Case<u8>> {
    cases(byte_inputs(), &C_MODES)
}

const fn byte_options(mode: Mode) -> ByteOptions {
    match mode {
        Mode::Ph => ByteOptions::ph(),
        Mode::Pha => ByteOptions::pha(),
        Mode::OpPh => ByteOptions::op_ph(),
        Mode::OpPha => ByteOptions::op_pha(),
        Mode::PhaAuto => ByteOptions::pha().with_joint_effort(JointEffort::Auto),
        Mode::PhaExact => ByteOptions::pha().with_joint_effort(JointEffort::Exact),
    }
}

#[divan::bench(args = byte_cases(true), name = concat!("bytes_encode", env!("PIVCO_BENCH_SUFFIX")))]
fn bytes_encode(bencher: Bencher, case: Case<u8>) {
    let input = &case.input.data;
    let opts = byte_options(case.mode);
    let mut out = Vec::new();
    bencher
        .counter(BytesCount::new(input.len()))
        .bench_local(|| {
            out.clear();
            pivco::advanced::compress_bytes_into(divan::black_box(input), opts, &mut out).unwrap();
            divan::black_box(&out);
        });
}

#[divan::bench(args = byte_cases(false), name = concat!("bytes_decode", env!("PIVCO_BENCH_SUFFIX")))]
fn bytes_decode(bencher: Bencher, case: Case<u8>) {
    let input = &case.input.data;
    let encoded = pivco::advanced::compress_bytes(input, byte_options(case.mode)).unwrap();
    let mut out = vec![0u8; input.len()];
    assert_eq!(
        pivco::decompress_bytes_into(&encoded, &mut out).unwrap(),
        input.len()
    );
    assert!(out == *input, "{case}: round trip mismatch");
    bencher
        .counter(BytesCount::new(input.len()))
        .bench_local(|| {
            pivco::decompress_bytes_into(divan::black_box(&encoded), &mut out).unwrap();
            divan::black_box(&out);
        });
}

// Keep both controls independent of the writer's layout policy. Only opcode
// bytes change. In particular, symbol bytes can themselves look like opcodes.
fn flat_layout(tree: &PivcoTree, vertical: bool) -> PivcoTree {
    let mut bytes = tree.to_bytes();
    let mut pos = 0;
    while pos < bytes.len() {
        pos += match TreeOpcode::from_byte(bytes[pos]).unwrap() {
            TreeOpcode::Leaf => 2,
            TreeOpcode::Internal => 1,
            TreeOpcode::Flat { depth } | TreeOpcode::VerticalFlat { depth } => {
                bytes[pos] = if vertical && depth < 8 {
                    TreeOpcode::VerticalFlat { depth }
                } else {
                    TreeOpcode::Flat { depth }
                }
                .to_byte();
                1 + (1 << depth)
            }
            op => panic!("unsupported tree opcode {op:?}"),
        };
    }
    PivcoTree::from_bytes(&bytes).unwrap()
}

fn dickens_layouts() -> &'static [&'static str] {
    if option_env!("PIVCO_BENCH_CI").is_some()
        || byte_inputs()
            .iter()
            .any(|i| i.name == "silesia.dickens" && i.data.len() >= 32_768)
    {
        &["horizontal", "vertical"]
    } else {
        &[]
    }
}

#[divan::bench(args = dickens_layouts(), name = concat!("dickens_flat_decode_into", env!("PIVCO_BENCH_SUFFIX")))]
fn dickens_flat_decode_into(bencher: Bencher, layout: &str) {
    let data = &ci_input("silesia.dickens").data;
    let opts = ByteOptions::pha().with_segment_blocks(0);
    let fitted = EncodedBytes::encode_with_options(data, opts).unwrap();
    let encode = |vertical| {
        EncodedBytes::encode_with_tree(data, flat_layout(fitted.as_view().tree(), vertical), opts)
            .unwrap()
    };
    let horizontal = encode(false);
    let vertical = encode(true);
    assert_eq!(horizontal.serialized_len(), vertical.serialized_len());
    assert!(
        horizontal.as_view().bodies() != vertical.as_view().bodies(),
        "no complete vertical tile"
    );
    let encoded = match layout {
        "horizontal" => horizontal,
        "vertical" => vertical,
        _ => unreachable!(),
    };
    let mut out = vec![0u8; data.len()];
    encoded.as_view().decode_into(&mut out).unwrap();
    assert!(&out == data, "{layout} round trip mismatch");
    bencher
        .counter(BytesCount::new(data.len()))
        .bench_local(|| {
            divan::black_box(&encoded)
                .as_view()
                .decode_into(&mut out)
                .unwrap();
            divan::black_box(&out);
        });
}

// These prefixes exercise the Flat4 single merge and Flat3 two-level
// merge with automatically fitted trees. Keep them out of the mode sweep.
fn root_inputs() -> Vec<&'static str> {
    ["hits.URL", "silesia.dickens"]
        .into_iter()
        .filter(|name| {
            option_env!("PIVCO_BENCH_CI").is_some()
                || pivco_bench::data_dir().join("bytes").join(name).is_file()
        })
        .collect()
}

#[divan::bench(args = root_inputs(), name = concat!("fast_root_decode_into", env!("PIVCO_BENCH_SUFFIX")))]
fn fast_root_decode_into(bencher: Bencher, name: &str) {
    let path = pivco_bench::data_dir().join("bytes").join(name);
    let mut data = std::fs::read(path).unwrap();
    data.truncate(pivco_bench::DEFAULT_MAX_BYTES);
    let opts = ByteOptions::pha()
        .with_joint_effort(JointEffort::Fast)
        .with_segment_blocks(0);
    let encoded = EncodedBytes::encode_with_options(&data, opts).unwrap();
    let tree = encoded.as_view().tree().to_bytes();
    assert_eq!(tree[0], TreeOpcode::Internal.to_byte());
    if name == "hits.URL" {
        assert_eq!(tree[1], TreeOpcode::Flat { depth: 4 }.to_byte());
    } else {
        assert!(matches!(
            TreeOpcode::from_byte(tree[1]).unwrap(),
            TreeOpcode::Flat { depth: 3 } | TreeOpcode::VerticalFlat { depth: 3 }
        ));
        assert_eq!(tree[10], TreeOpcode::Internal.to_byte());
    }
    let mut out = vec![0; data.len()];
    encoded.as_view().decode_into(&mut out).unwrap();
    assert!(out == data);
    bencher
        .counter(BytesCount::new(data.len()))
        .bench_local(|| {
            divan::black_box(&encoded)
                .as_view()
                .decode_into(&mut out)
                .unwrap();
            divan::black_box(&out);
        });
}

// Exercise the already-parsed view used by array readers. AdvEngineID combines
// sparse constant merges and a flat subtree in PH D3.
fn d3_inputs() -> Vec<&'static Input<u8>> {
    if option_env!("PIVCO_BENCH_CI").is_some() {
        vec![ci_input("hits.AdvEngineID.u8")]
    } else {
        byte_inputs().iter().collect()
    }
}

#[divan::bench(args = d3_inputs(), name = concat!("ph_d3_decode_into", env!("PIVCO_BENCH_SUFFIX")))]
fn ph_d3_decode_into(bencher: Bencher, input: &Input<u8>) {
    let opts = ByteOptions::ph()
        .with_segment_blocks(0)
        .with_joint_effort(JointEffort::Shallow(ShallowDepth::D3));
    let encoded = EncodedBytes::encode_with_options(&input.data, opts).unwrap();
    let mut out = vec![0u8; input.data.len()];
    encoded.as_view().decode_into(&mut out).unwrap();
    assert!(out == input.data, "{input}: round trip mismatch");
    bencher
        .counter(BytesCount::new(input.data.len()))
        .bench_local(|| {
            divan::black_box(&encoded)
                .as_view()
                .decode_into(&mut out)
                .unwrap();
            divan::black_box(&out);
        });
}

#[cfg(all(pivco_c, not(codspeed)))]
#[divan::bench(args = c_byte_cases(), name = concat!("c_bytes_encode", env!("PIVCO_BENCH_SUFFIX")))]
fn c_bytes_encode(bencher: Bencher, case: Case<u8>) {
    use pivco_bench::c;
    let input = &case.input.data;
    let opts = byte_options(case.mode);
    let mut out = vec![0u8; c::compress_bound(input.len())];
    bencher
        .counter(BytesCount::new(input.len()))
        .bench_local(|| {
            divan::black_box(c::compress_with_effort(
                divan::black_box(input),
                opts.pha_enabled(),
                opts.joint_effort(),
                &mut out,
            ))
        });
}

#[cfg(all(pivco_c, not(codspeed)))]
#[divan::bench(args = c_byte_cases(), name = concat!("c_bytes_decode", env!("PIVCO_BENCH_SUFFIX")))]
fn c_bytes_decode(bencher: Bencher, case: Case<u8>) {
    use pivco_bench::c;
    let input = &case.input.data;
    let opts = byte_options(case.mode);
    let mut encoded = vec![0u8; c::compress_bound(input.len())];
    let len = c::compress_with_effort(input, opts.pha_enabled(), opts.joint_effort(), &mut encoded);
    encoded.truncate(len);
    let mut out = vec![0u8; input.len()];
    assert_eq!(c::decompress(&encoded, &mut out), input.len());
    assert!(out == *input, "{case}: round trip mismatch");
    bencher
        .counter(BytesCount::new(input.len()))
        .bench_local(|| {
            divan::black_box(c::decompress(divan::black_box(&encoded), &mut out));
            divan::black_box(&out);
        });
}

// Local-only streaming comparison. CI keeps the existing end-to-end cases.
#[cfg(not(codspeed))]
#[path = "../../examples/support/tree_cache.rs"]
mod tree_cache;

#[cfg(not(codspeed))]
#[divan::bench(args = [false, true])]
fn streaming(bencher: Bencher, cached: bool) {
    use pivco::{Compressor, Strategy};
    let inputs = byte_inputs();
    let mut encoder = Compressor::new();
    let mut out = Vec::new();
    bencher
        .counter(BytesCount::new(
            inputs.iter().map(|i| i.data.len()).sum::<usize>(),
        ))
        .bench_local(|| {
            for input in inputs {
                let mut cache = tree_cache::TreeCache::new(Strategy::Balanced);
                for chunk in input.data.chunks(65536) {
                    out.clear();
                    if cached {
                        cache.compress_into(&mut encoder, chunk, &mut out).unwrap();
                    } else {
                        encoder
                            .compress_into(chunk, Strategy::Balanced, &mut out)
                            .unwrap();
                    }
                    divan::black_box(&out);
                }
            }
        });
}
