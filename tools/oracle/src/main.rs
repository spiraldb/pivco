// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

mod measure;

use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;

use clap::{Arg, ArgMatches, Command, value_parser};
use pivco::cost::{Model, Target, oracle};
use pivco::{ByteOptions, BytesView, JointEffort, PivcoTree, compress_bytes, histogram};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn cli() -> Command {
    let default_backend = match Target::detect() {
        Target::Avx512 => "avx512",
        Target::Avx2 => "avx2",
        Target::Neon => "neon",
    };
    Command::new("pivco-oracle")
        .about("Search size and decode tradeoffs for a raw byte column")
        .arg(
            Arg::new("input")
                .required(true)
                .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("mode")
                .long("mode")
                .default_value("pha")
                .value_parser(["ph", "pha"]),
        )
        .arg(
            Arg::new("backend")
                .long("backend")
                .default_value(default_backend)
                .value_parser(["neon", "avx2", "avx512"])
                .help("SIMD cost profile"),
        )
        .arg(
            Arg::new("orders")
                .long("orders")
                .value_delimiter(',')
                .default_value("frequency,exact,natural")
                .value_parser(["frequency", "exact", "fast", "natural"]),
        )
        .arg(
            Arg::new("variants")
                .long("variants")
                .value_delimiter(',')
                .default_value("full")
                .value_parser(["full", "horizontal"]),
        )
        .arg(
            Arg::new("measure")
                .long("measure")
                .action(clap::ArgAction::SetTrue)
                .help("Time checked whole-column decode against Fast and Exact"),
        )
        .arg(
            Arg::new("screen")
                .long("screen")
                .requires_all(["trees", "output"])
                .action(clap::ArgAction::SetTrue)
                .help("Score trees on a sample without timing decode"),
        )
        .group(clap::ArgGroup::new("replay").args(["measure", "screen"]))
        .arg(
            Arg::new("trees")
                .long("trees")
                .requires("replay")
                .value_parser(value_parser!(PathBuf))
                .help("Replay search output or {label, tree} JSON Lines instead of searching"),
        )
        .arg(
            Arg::new("limit")
                .long("limit")
                .default_value("32")
                .value_parser(value_parser!(usize))
                .requires("measure")
                .conflicts_with("trees")
                .help("Maximum new candidates to time (0 for all)"),
        )
        .arg(
            Arg::new("include-default")
                .long("include-default")
                .requires("measure")
                .action(clap::ArgAction::SetTrue)
                .help("Also time the default encoder with segment selection enabled"),
        )
        .arg(
            Arg::new("presets")
                .long("presets")
                .requires("measure")
                .num_args(0..)
                .value_delimiter(',')
                .value_parser(measure::PRESETS.map(|(name, _)| name))
                .help(
                    "Also time encoder presets of the --mode family \
                     (ph: ph,fast; pha: pha,fast-pha,pha-exact); no value times all of them",
                ),
        )
        .arg(
            Arg::new("aa")
                .long("aa")
                .requires("measure")
                .action(clap::ArgAction::SetTrue)
                .help("Also time a copy of the reference stream and print the A/A ratio"),
        )
        .arg(
            Arg::new("size-budgets")
                .long("size-budgets")
                .requires("presets")
                .num_args(0..)
                .value_delimiter(',')
                .value_parser(measure::SIZE_BUDGETS.map(|(value, ..)| value))
                .help(
                    "Also time the size-budget modes, encoded from the --mode family's base \
                     preset for the measured backend; no value times all four",
                ),
        )
        .arg(
            Arg::new("schedule")
                .long("schedule")
                .requires("measure")
                .value_parser(value_parser!(u64))
                .help("Seed for shuffling the timed decode order"),
        )
        .arg(
            Arg::new("rounds")
                .long("rounds")
                .requires("measure")
                .default_value("16")
                .value_parser(value_parser!(u32).range(4..))
                .help("Timing rounds (multiple of four)"),
        )
        .arg(
            Arg::new("min-sample-ms")
                .long("min-sample-ms")
                .requires("measure")
                .default_value("2")
                .value_parser(value_parser!(f64))
                .help("Shortest timed sample per stream in milliseconds (0 for a fixed batch)"),
        )
        .arg(
            Arg::new("output")
                .long("output")
                .short('o')
                .value_parser(value_parser!(PathBuf))
                .help("Save candidate trees or timings in a new JSON Lines file"),
        )
}

fn main() -> Result<()> {
    let args = cli().get_matches();
    let input = fs::read(args.get_one::<PathBuf>("input").unwrap())?;
    if input.is_empty() {
        return Err("oracle input is empty".into());
    }
    let model = Model::new(match args.get_one::<String>("backend").unwrap().as_str() {
        "avx512" => Target::Avx512,
        "avx2" => Target::Avx2,
        _ => Target::Neon,
    });
    let pha = args.get_one::<String>("mode").unwrap() == "pha";
    let measure = args.get_flag("measure");
    if measure {
        oracle::select_backend(model.target)?;
        if !args.get_one::<u32>("rounds").unwrap().is_multiple_of(4) {
            return Err("--rounds must be a multiple of four".into());
        }
        let min = *args.get_one::<f64>("min-sample-ms").unwrap();
        if !(min.is_finite() && min >= 0.) {
            return Err("--min-sample-ms must be finite and at least 0".into());
        }
    }
    if args.get_flag("screen") {
        return measure::screen(&input, model, pha, &args);
    }
    let column = Column::new(input, model, pha)?;
    if measure {
        return column.measure(&args);
    }
    let mut out = output(&args)?;
    column.search(&args, &mut out)?;
    if let Some(mut file) = out {
        file.flush()?;
    }
    Ok(())
}

fn output(args: &ArgMatches) -> Result<Option<BufWriter<fs::File>>> {
    Ok(match args.get_one::<PathBuf>("output") {
        Some(path) => Some(BufWriter::new(fs::File::create_new(path)?)),
        None => None,
    })
}

struct Column {
    input: Vec<u8>,
    model: Model,
    pha: bool,
    fast: PivcoTree,
    exact: PivcoTree,
}

fn options(fast: bool, pha: bool) -> ByteOptions {
    let opts = if fast {
        ByteOptions::fast()
    } else {
        ByteOptions::ph().with_joint_effort(JointEffort::Exact)
    };
    opts.with_pha(pha).with_segment_blocks(0)
}

fn hex(data: &[u8]) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(data.len() * 2);
    for b in data {
        write!(s, "{b:02x}").expect("string write");
    }
    s
}

impl Column {
    fn new(input: Vec<u8>, model: Model, pha: bool) -> Result<Self> {
        let fit = |fast| -> pivco::Result<PivcoTree> {
            let stream = compress_bytes(&input, options(fast, pha))?;
            Ok(BytesView::parse(&stream, &mut Vec::new())?.tree().clone())
        };
        Ok(Self {
            fast: fit(true)?,
            exact: fit(false)?,
            input,
            model,
            pha,
        })
    }

    fn search(
        &self,
        args: &ArgMatches,
        out: &mut Option<BufWriter<fs::File>>,
    ) -> Result<Vec<Vec<String>>> {
        let mut groups = Vec::new();
        let counts = histogram(&self.input);
        let rows = self.input.len().min(pivco::BYTE_BLOCK_SIZE);
        let mut seen = std::collections::HashSet::new();
        let mut summary = io::stdout().lock();
        writeln!(
            summary,
            "Model estimates for {rows} rows per block (unpadded)"
        )?;
        writeln!(
            summary,
            "Order       Layout       Trees   Min bytes   Fastest ns"
        )?;
        for name in args.get_many::<String>("orders").unwrap() {
            let mut order: Vec<u8> = match name.as_str() {
                "exact" => self.exact.rank_to_sym().to_vec(),
                "fast" => self.fast.rank_to_sym().to_vec(),
                _ => (0..=255).collect(),
            };
            order.retain(|&s| counts[usize::from(s)] > 0);
            if name == "frequency" {
                order.sort_unstable_by_key(|&s| (std::cmp::Reverse(counts[usize::from(s)]), s));
            }
            if !seen.insert(order.clone()) {
                continue;
            }
            for variant in args.get_many::<String>("variants").unwrap() {
                let frontier = oracle::search(
                    self.model,
                    &self.exact,
                    &counts,
                    &order,
                    rows,
                    self.pha,
                    variant == "full",
                )?;
                let smallest = frontier.first().ok_or("empty frontier")?;
                let fastest = frontier.last().ok_or("empty frontier")?;
                writeln!(
                    summary,
                    "{name:<11} {variant:<12} {:>5} {:>11} {:>12.1}",
                    frontier.len(),
                    smallest.bytes,
                    fastest.decode_ns
                )?;
                if args.get_flag("measure") {
                    groups.push(frontier.iter().map(|c| hex(&c.tree.to_bytes())).collect());
                } else if let Some(file) = out {
                    for c in frontier {
                        let estimate = self.model.estimate(&c.tree, &counts, rows, self.pha)?;
                        let row = serde_json::json!({
                            "order": name,
                            "layout": variant,
                            "bytes": c.bytes,
                            "decode_ns": c.decode_ns,
                            "model_bytes": estimate.bytes(),
                            "model_decode_ns": estimate.decode_ns(),
                            "tree": hex(&c.tree.to_bytes()),
                        });
                        writeln!(file, "{row}")?;
                    }
                }
            }
        }
        Ok(groups)
    }
}
