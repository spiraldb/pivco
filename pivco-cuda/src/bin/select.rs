// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use pivco_cuda::selector::{BALANCED_BUDGET_PCT, COMPACT_BUDGET_PCT, Target, select};
use serde_json::{Value, json};
use std::{env, fs, path::Path};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<_> = env::args().collect();
    let tune = args.last().is_some_and(|arg| arg == "--tune");
    if tune {
        args.pop();
        if !cfg!(feature = "cuda") {
            return Err("--tune requires the cuda and selector features".into());
        }
    }
    if !(5..=7).contains(&args.len()) {
        return Err(
            "usage: select INPUT MODEL.json cpu|gpu|shared NEW_DIR [balanced|compact|BUDGET_PCT] [TOP_K=1] [--tune]".into(),
        );
    }
    let target = match args[3].as_str() {
        "cpu" => Target::Cpu,
        "gpu" => Target::Gpu,
        "shared" => Target::Shared,
        _ => return Err("target must be cpu, gpu or shared".into()),
    };
    let out = Path::new(&args[4]);
    if out.try_exists()? {
        return Err("output directory already exists".into());
    }
    let data = fs::read(&args[1])?;
    let model: Value = serde_json::from_slice(&fs::read(&args[2])?)?;
    let pct = match args.get(5).map(String::as_str) {
        Some("balanced") => Some(BALANCED_BUDGET_PCT),
        Some("compact") => Some(COMPACT_BUDGET_PCT),
        Some(value) => Some(value.parse()?),
        None => None,
    };
    let top = args.get(6).map_or("1", String::as_str).parse()?;
    if tune
        && (!matches!(target, Target::Gpu) || top != 1 || model["identity"]["family"] != "mixed")
    {
        return Err("--tune requires gpu, a mixed model and TOP_K=1".into());
    }
    let selection = select(&data, &model, target, pct, top)?;
    #[cfg(feature = "cuda")]
    let trial = if tune {
        Some(pivco_cuda::selector::tune_layout(
            &data,
            &selection.picks[0],
        )?)
    } else {
        None
    };
    fs::create_dir(out)?;
    let mut picks = Vec::new();
    for (i, pick) in selection.picks.iter().enumerate() {
        let file = format!("{i}.piv");
        #[cfg(feature = "cuda")]
        if let Some(trial) = &trial {
            fs::write(out.join(&file), &trial.wire)?;
            picks.push(json!({
                "file":file, "name":trial.name, "bytes":trial.wire.len(),
                "measured_ns":trial.measured_ns, "tested":trial.tested,
                "original":{"name":pick.name, "bytes":pick.wire.len(),
                            "predicted_ns":pick.predicted_ns, "measured_ns":trial.original_ns}
            }));
            continue;
        }
        fs::write(out.join(&file), &pick.wire)?;
        let mut row = json!({"name":pick.name,"file":file,"bytes":pick.wire.len(),"predicted_ns":pick.predicted_ns});
        if let Some([cpu, gpu]) = pick.relative_times {
            row["cpu_time_ratio"] = json!(cpu);
            row["gpu_time_ratio"] = json!(gpu);
        }
        picks.push(row);
    }
    let report = json!({
        "target": args[3],
        "input_bytes": data.len(),
        "budget_pct": selection.budget_pct,
        "minimum_bytes": selection.minimum_bytes,
        "limit_bytes": selection.limit_bytes,
        "picks": picks,
    });
    fs::write(
        out.join("selection.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{report}");
    Ok(())
}
