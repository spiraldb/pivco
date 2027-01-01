// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use std::process::Command;

fn oracle() -> Command {
    Command::new(env!("CARGO_BIN_EXE_pivco-oracle"))
}

#[test]
fn standalone_search() {
    let dir = std::env::temp_dir().join(format!("pivco-oracle-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let input = dir.join("input");
    let file = dir.join("frontier.jsonl");
    std::fs::write(&input, b"abbcccccdddddddd").unwrap();
    let result = oracle()
        .arg(&input)
        .args(["--orders", "natural", "--output"])
        .arg(&file)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(String::from_utf8_lossy(&result.stdout).contains("natural"));
    let rows = std::fs::read_to_string(&file).unwrap();
    for row in rows.lines() {
        let row: serde_json::Value = serde_json::from_str(row).unwrap();
        assert_eq!(
            (row["order"].as_str(), row["layout"].as_str()),
            (Some("natural"), Some("full"))
        );
        assert!(row["bytes"].as_u64().is_some() && row["model_decode_ns"].as_f64().is_some());
        let wire = row["tree"].as_str().unwrap();
        let bytes: Vec<_> = (0..wire.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&wire[i..i + 2], 16).unwrap())
            .collect();
        assert_eq!(
            pivco::PivcoTree::from_bytes(&bytes).unwrap().rank_to_sym(),
            b"abcd"
        );
    }
    let result = oracle().arg(&input).arg("-o").arg(&input).output().unwrap();
    assert!(!result.status.success());
    assert_eq!(std::fs::read(&input).unwrap(), b"abbcccccdddddddd");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn screen_prices_raw_blocks() {
    let dir = std::env::temp_dir().join(format!("pivco-screen-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let input = dir.join("input");
    let trees = dir.join("trees.jsonl");
    let scores = dir.join("scores.jsonl");
    let data: Vec<u8> = (0..pivco::BYTE_BLOCK_SIZE).map(|i| i as u8).collect();
    std::fs::write(&input, data).unwrap();
    let symbols: String = (0u8..=255).map(|x| format!("{x:02x}")).collect();
    std::fs::write(
        &trees,
        serde_json::json!({"tree": format!("08{symbols}")}).to_string(),
    )
    .unwrap();
    let result = oracle()
        .arg(input)
        .args(["--backend", "avx2", "--screen", "--trees"])
        .arg(trees)
        .arg("-o")
        .arg(&scores)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let row: serde_json::Value = serde_json::from_slice(&std::fs::read(scores).unwrap()).unwrap();
    let model = pivco::cost::Model::new(pivco::cost::Target::Avx2);
    let raw = pivco::cost::oracle::raw_decode_ns(model, pivco::BYTE_BLOCK_SIZE).unwrap();
    assert_eq!(row["column_ns"], raw);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn reject_unknown_flag() {
    let result = oracle().args(["input", "--unknown", "0"]).output().unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("--unknown"));
}

#[test]
fn measure_and_replay() {
    #[cfg(target_arch = "x86_64")]
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    if !cfg!(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )) {
        return;
    }
    let dir = std::env::temp_dir().join(format!("pivco-replay-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let input = dir.join("input");
    let trees = dir.join("trees.jsonl");
    let times = dir.join("times.jsonl");
    std::fs::write(&input, b"abbcccccdddddddd".repeat(2200)).unwrap();
    let invalid = oracle()
        .arg(&input)
        .args(["--measure", "--rounds", "6"])
        .output()
        .unwrap();
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("multiple of four"));
    std::fs::write(&trees, "{\"label\": \"invalid\", \"tree\": \"+f\"}\n").unwrap();
    let invalid = oracle()
        .arg(&input)
        .args(["--measure", "--trees"])
        .arg(&trees)
        .arg("-o")
        .arg(&times)
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("hexadecimal"));
    assert!(!times.exists());
    std::fs::remove_file(&trees).unwrap();
    let search = oracle().arg(&input).arg("-o").arg(&trees).output().unwrap();
    assert!(search.status.success());
    // Replaying the same trees in upper-case hex must not add candidates.
    let mut rows = std::fs::read_to_string(&trees).unwrap();
    for line in rows.clone().lines() {
        let mut row: serde_json::Value = serde_json::from_str(line).unwrap();
        row["tree"] = row["tree"].as_str().unwrap().to_uppercase().into();
        rows.push_str(&format!("{row}\n"));
    }
    std::fs::write(&trees, rows).unwrap();
    let run = oracle()
        .arg(&input)
        .args([
            "--measure",
            "--include-default",
            "--schedule",
            "3",
            "--rounds",
            "4",
            "--trees",
        ])
        .arg(&trees)
        .arg("-o")
        .arg(&times)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let raw = std::fs::read_to_string(&times).unwrap();
    let rows: Vec<serde_json::Value> = raw
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let scores = dir.join("scores.jsonl");
    let screen = oracle()
        .arg(&input)
        .args(["--screen", "--trees"])
        .arg(&trees)
        .arg("-o")
        .arg(&scores)
        .output()
        .unwrap();
    assert!(
        screen.status.success(),
        "{}",
        String::from_utf8_lossy(&screen.stderr)
    );
    let scores = std::fs::read_to_string(scores).unwrap();
    let mut expected: std::collections::BTreeMap<_, _> = rows
        .iter()
        .filter(|r| {
            r["labels"]
                .as_array()
                .unwrap()
                .contains(&serde_json::json!("candidate"))
        })
        .map(|r| (r["tree"].as_str().unwrap(), r))
        .collect();
    assert!(!expected.is_empty());
    for line in scores.lines() {
        let score: serde_json::Value = serde_json::from_str(line).unwrap();
        let measured = expected.remove(score["tree"].as_str().unwrap()).unwrap();
        assert_eq!(score["bytes"], measured["bytes"]);
        assert_eq!(score["column_ns"], measured["column_ns"]);
    }
    assert!(expected.is_empty());
    let labels: Vec<Vec<&str>> = rows
        .iter()
        .map(|r| {
            r["labels"]
                .as_array()
                .unwrap()
                .iter()
                .map(|l| l.as_str().unwrap())
                .collect()
        })
        .collect();
    assert!(labels.iter().flatten().any(|&l| l == "fast"));
    assert!(labels.iter().flatten().any(|&l| l == "exact"));
    assert!(
        labels
            .iter()
            .all(|l| l.iter().filter(|&&x| x == "candidate").count() <= 1)
    );
    assert!(
        String::from_utf8_lossy(&run.stdout)
            .contains(&format!("{} distinct trees,", rows.len() - 1))
    );
    let default = pivco::compress_bytes(
        &std::fs::read(&input).unwrap(),
        pivco::ByteOptions::default(),
    )
    .unwrap();
    let base = rows.iter().find(|r| r["tree"] == "@default").unwrap();
    assert_eq!(base["block"], pivco::BYTE_BLOCK_SIZE);
    assert_eq!(base["labels"], serde_json::json!(["default"]));
    assert_eq!(base["bytes"].as_u64(), Some(default.len() as u64));
    assert!(base["model_decode_ns"].is_null());
    for row in &rows {
        assert!(row["column_ns"].as_f64().is_some_and(|ns| ns > 0.));
        assert_eq!(row["times_ns"].as_array().unwrap().len(), 4);
        assert!(row["bytes"].as_u64().is_some() && row["tree"].as_str().is_some());
        assert!(row["batch"].as_u64().is_some_and(|batch| batch >= 1));
        let ops: f64 = row["ops"]
            .as_object()
            .unwrap()
            .values()
            .map(|v| v.as_f64().unwrap())
            .sum();
        let model_ns = row["model_ns"].as_f64().unwrap();
        assert!((ops - model_ns).abs() <= 1e-9 * model_ns.max(1.0), "{row}");
        assert!(row["steps"].is_object() && row["trees_used"].as_u64().is_some());
    }
    let run = oracle()
        .arg(&input)
        .args(["--measure", "--limit", "1", "--rounds", "4"])
        .output()
        .unwrap();
    assert!(run.status.success());
    assert!(String::from_utf8_lossy(&run.stdout).contains("Decode GB/s"));
    std::fs::remove_dir_all(dir).unwrap();
}

/// Measure `input` with `--presets` and return the JSON Lines rows and stdout.
fn measure_presets_run(
    input: &std::path::Path,
    out: &std::path::Path,
    mode: &str,
    presets: &[&str],
) -> std::process::Output {
    let mut cmd = oracle();
    cmd.arg(input)
        .args(["--measure", "--mode", mode, "--limit", "2", "--rounds", "4"])
        .args(["--min-sample-ms", "0", "--output"])
        .arg(out)
        .arg("--presets");
    cmd.args(presets);
    cmd.output().unwrap()
}

#[test]
fn measure_presets() {
    if !cfg!(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )) {
        return;
    }
    let dir = std::env::temp_dir().join(format!("pivco-oracle-presets-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let input = dir.join("input");
    // Runs of one byte between noisy stretches, so adaptive bitmaps change the size.
    let data: Vec<u8> = (0..20_000u32)
        .map(|i| {
            if (i / 512) % 8 != 0 {
                0
            } else {
                (i.wrapping_mul(2_654_435_761) >> 26) as u8
            }
        })
        .collect();
    std::fs::write(&input, &data).unwrap();
    let rows = |path: &std::path::Path| -> Vec<serde_json::Value> {
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    };
    let size = |opts: pivco::ByteOptions| pivco::compress_bytes(&data, opts).unwrap().len() as u64;

    // A ph run times only ph-family streams, and never takes a pha preset as floor or reference.
    let ph = dir.join("ph.jsonl");
    let run = measure_presets_run(&input, &ph, "ph", &[]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        stdout.contains("ph family") && stdout.contains("ref ph"),
        "{stdout}"
    );
    let ph_rows = rows(&ph);
    let trees: Vec<_> = ph_rows
        .iter()
        .map(|r| r["tree"].as_str().unwrap())
        .collect();
    assert!(
        trees.contains(&"@ph") && trees.contains(&"@fast"),
        "{trees:?}"
    );
    for row in &ph_rows {
        assert_eq!(row["mode"], "ph");
        assert_eq!(row["block"], pivco::BYTE_BLOCK_SIZE);
        assert_eq!(row["input_bytes"], data.len());
        assert!(row["backend"].as_str().is_some() && row["build"].as_str().is_some());
        assert!(!matches!(
            row["tree"].as_str(),
            Some("@pha" | "@fast-pha" | "@pha-exact")
        ));
    }
    let bytes = |rows: &[serde_json::Value], tree: &str| {
        rows.iter().find(|r| r["tree"] == tree).unwrap()["bytes"]
            .as_u64()
            .unwrap()
    };
    assert_eq!(bytes(&ph_rows, "@ph"), size(pivco::ByteOptions::ph()));
    assert_eq!(bytes(&ph_rows, "@fast"), size(pivco::ByteOptions::fast()));
    let pha_size = size(pivco::ByteOptions::pha());
    assert_ne!(pha_size, size(pivco::ByteOptions::ph()));

    // Naming a preset from the other family is an error, not a silent mix.
    let run = measure_presets_run(&input, &dir.join("mixed.jsonl"), "ph", &["pha"]);
    assert!(!run.status.success());
    assert!(String::from_utf8_lossy(&run.stderr).contains("outside the --mode ph family"));

    let pha = dir.join("pha.jsonl");
    let run = measure_presets_run(&input, &pha, "pha", &["pha,pha-exact"]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let pha_rows = rows(&pha);
    assert!(pha_rows.iter().all(|r| r["mode"] == "pha"));
    assert_eq!(bytes(&pha_rows, "@pha"), pha_size);
    assert_eq!(
        bytes(&pha_rows, "@pha-exact"),
        size(pivco::ByteOptions::pha().with_joint_effort(pivco::JointEffort::Exact))
    );
    assert!(!pha_rows.iter().any(|r| r["tree"] == "@fast-pha"));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn measure_size_budgets_per_family() {
    if !cfg!(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )) {
        return;
    }
    let dir = std::env::temp_dir().join(format!("pivco-modes-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let input = dir.join("input");
    let data: Vec<u8> = (0..24_000u32)
        .map(|i| {
            if (i / 512) % 8 != 0 {
                0
            } else {
                (i.wrapping_mul(2_654_435_761) >> 26) as u8
            }
        })
        .collect();
    std::fs::write(&input, &data).unwrap();
    let target = pivco::cost::Target::detect();
    for (mode, base) in [
        ("ph", pivco::ByteOptions::ph()),
        ("pha", pivco::ByteOptions::pha()),
    ] {
        let out = dir.join(format!("{mode}.jsonl"));
        let run = oracle()
            .arg(&input)
            .args(["--measure", "--mode", mode, "--limit", "2", "--rounds", "4"])
            .args(["--min-sample-ms", "0", "--presets", "--size-budgets"])
            .arg("--aa")
            .arg("-o")
            .arg(&out)
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let stdout = String::from_utf8_lossy(&run.stdout);
        assert!(stdout.contains("x vs pool best"), "{stdout}");
        let rows: Vec<serde_json::Value> = std::fs::read_to_string(&out)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        for (budget, name, pct) in [
            (pivco::SizeBudget::XSmall, "@xsmall", 1),
            (pivco::SizeBudget::Small, "@small", 5),
            (pivco::SizeBudget::Regular, "@regular", 20),
            (pivco::SizeBudget::Fast, "@budget-fast", 50),
        ] {
            let row = rows.iter().find(|r| r["tree"] == name).unwrap();
            assert_eq!(row["tier_pct"], pct);
            assert_eq!(row["mode"], mode);
            assert!(row["encode_ns"].as_f64().unwrap() > 0.);
            let mut buf = Vec::new();
            let choice =
                pivco::compress_bytes_budgeted_into(&data, base, budget, target, &mut buf).unwrap();
            assert_eq!(choice.options.pha_enabled, mode == "pha");
            assert_eq!(row["bytes"].as_u64(), Some(buf.len() as u64));
            assert_eq!(pivco::decompress_bytes(&buf).unwrap(), data);
        }
        // The A/A copy is of the family's base preset, next to the modes.
        let copy = rows.iter().find(|r| r["tree"] == "@aa").unwrap();
        assert_eq!(copy["aa_of"], mode);
        assert!(copy.get("tier_pct").is_none());
        // Only the run's own family appears among the presets.
        let presets: Vec<_> = rows
            .iter()
            .filter(|r| r.get("tier_pct").is_none() && r["tree"].as_str().unwrap().starts_with('@'))
            .filter(|r| r["tree"] != "@aa")
            .map(|r| r["tree"].as_str().unwrap().to_string())
            .collect();
        let want: &[&str] = if mode == "ph" {
            &["@ph", "@fast"]
        } else {
            &["@pha", "@fast-pha", "@pha-exact"]
        };
        assert_eq!(presets, want);
    }
    // Without presets there is no encoder floor to compare against.
    let run = oracle()
        .arg(&input)
        .args(["--measure", "--size-budgets"])
        .output()
        .unwrap();
    assert!(!run.status.success());
    std::fs::remove_dir_all(dir).unwrap();
}

fn measure_rows(
    input: &std::path::Path,
    out: &std::path::Path,
    args: &[&str],
) -> (String, Vec<serde_json::Value>) {
    let run = oracle()
        .arg(input)
        .args([
            "--measure",
            "--limit",
            "2",
            "--rounds",
            "4",
            "--schedule",
            "5",
        ])
        .args(args)
        .arg("-o")
        .arg(out)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let rows = std::fs::read_to_string(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    std::fs::remove_file(out).unwrap();
    (String::from_utf8_lossy(&run.stdout).into_owned(), rows)
}

fn budget_line(stdout: &str, prefix: &str) -> String {
    let line = stdout.lines().find(|l| l.starts_with(prefix)).unwrap();
    line.split_whitespace().nth(1).unwrap().to_string()
}

#[test]
fn measure_aa_and_batches() {
    if !cfg!(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )) {
        return;
    }
    let dir = std::env::temp_dir().join(format!("pivco-aa-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let input = dir.join("input");
    let times = dir.join("times.jsonl");
    let data = b"abbcccccdddddddd".repeat(1024);
    std::fs::write(&input, &data).unwrap();
    let base = 512_000u64.div_ceil(data.len() as u64);
    let presets = ["--mode", "pha", "--presets", "pha,fast-pha"];
    let mut with_aa = presets.to_vec();
    with_aa.extend(["--aa", "--min-sample-ms", "0.2"]);
    let (stdout, rows) = measure_rows(&input, &times, &with_aa);
    for row in &rows {
        assert!(row["batch"].as_u64().unwrap() >= base, "{row}");
    }
    let copies: Vec<_> = rows.iter().filter(|r| r["tree"] == "@aa").collect();
    assert_eq!(copies.len(), 1);
    let pha = rows.iter().find(|r| r["tree"] == "@pha").unwrap();
    assert_eq!(copies[0]["bytes"], pha["bytes"]);
    assert_eq!(copies[0]["aa_of"], "pha");
    assert_eq!(copies[0]["mode"], "pha");
    assert_eq!(copies[0]["labels"], serde_json::json!(["@aa"]));
    // The copy holds the same bytes, so the model's breakdown matches the reference's.
    assert!(copies[0]["model_ns"].as_f64().is_some());
    assert_eq!(copies[0]["model_ns"], pha["model_ns"]);
    assert_eq!(copies[0]["ops"], pha["ops"]);
    let lines: Vec<_> = stdout
        .lines()
        .filter(|l| l.starts_with("A/A pha vs copy "))
        .collect();
    assert_eq!(lines.len(), 1, "{stdout}");
    let words: Vec<_> = lines[0].split_whitespace().collect();
    let rounds: Vec<_> = words[6].split("..").collect();
    for x in [words[4], rounds[0], rounds[1]] {
        let x: f64 = x.parse().unwrap();
        assert!(x.is_finite() && x > 0., "{}", lines[0]);
    }
    // The copy never enters a pick or the floor: the tier sizes match a run without it.
    let (plain, rows) = measure_rows(&input, &times, &presets);
    assert!(!plain.contains("A/A"));
    assert!(
        rows.iter()
            .all(|r| r["tree"] != "@aa" && r.get("aa_of").is_none())
    );
    for t in ["+1%", "+5%", "+20%", "+50%"] {
        assert_eq!(budget_line(&stdout, t), budget_line(&plain, t), "{t}");
    }
    // Without presets the reference falls back to Exact.
    let (_, rows) = measure_rows(&input, &times, &["--min-sample-ms", "0", "--aa"]);
    assert!(rows.iter().any(|r| r["aa_of"] == "exact"));
    for row in &rows {
        assert_eq!(row["batch"].as_u64(), Some(base));
    }
    for bad in ["-1", "inf", "NaN"] {
        let run = oracle()
            .arg(&input)
            .args(["--measure", "--min-sample-ms", bad])
            .output()
            .unwrap();
        assert!(!run.status.success(), "{bad}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}
