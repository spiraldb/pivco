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
fn reject_invalid_block_size() {
    let result = oracle().args(["input", "--block", "0"]).output().unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("--block"));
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
    std::fs::write(&input, b"abbcccccdddddddd".repeat(1024)).unwrap();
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
        pivco::ByteOptions::default()
            .with_block_size(16384)
            .with_pha(true),
    )
    .unwrap();
    let base = rows.iter().find(|r| r["tree"] == "@default").unwrap();
    assert_eq!(base["labels"], serde_json::json!(["default"]));
    assert_eq!(base["bytes"].as_u64(), Some(default.len() as u64));
    assert!(base["model_decode_ns"].is_null());
    for row in &rows {
        assert_eq!(row["times_ns"].as_array().unwrap().len(), 4);
        assert!(row["bytes"].as_u64().is_some() && row["tree"].as_str().is_some());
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

#[test]
fn measure_presets() {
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
    let dir = std::env::temp_dir().join(format!("pivco-presets-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let input = dir.join("input");
    let trees = dir.join("trees.jsonl");
    let times = dir.join("times.jsonl");
    let data = b"abbcccccdddddddd".repeat(1024);
    std::fs::write(&input, &data).unwrap();
    // Policy names and `@` rows are reserved for policy rows.
    for label in ["pha", "default", "@x"] {
        std::fs::write(
            &trees,
            format!("{{\"label\": \"{label}\", \"tree\": \"00\"}}\n"),
        )
        .unwrap();
        let run = oracle()
            .arg(&input)
            .args(["--measure", "--trees"])
            .arg(&trees)
            .output()
            .unwrap();
        assert!(!run.status.success());
        assert!(String::from_utf8_lossy(&run.stderr).contains("`label`"));
    }
    let run = oracle()
        .arg(&input)
        .args([
            "--measure",
            "--presets",
            "ph,pha,fast,pha-exact",
            "--limit",
            "2",
            "--rounds",
            "4",
            "-o",
        ])
        .arg(&times)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let rows: Vec<serde_json::Value> = std::fs::read_to_string(&times)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let options = [
        ("ph", pivco::ByteOptions::ph()),
        ("pha", pivco::ByteOptions::pha()),
        ("fast", pivco::ByteOptions::fast()),
        (
            "pha-exact",
            pivco::ByteOptions::pha().with_joint_effort(pivco::JointEffort::Exact),
        ),
    ];
    for (name, opts) in options {
        let matches: Vec<_> = rows
            .iter()
            .filter(|r| r["tree"] == format!("@{name}"))
            .collect();
        assert_eq!(matches.len(), 1, "{name}");
        let row = matches[0];
        assert_eq!(row["labels"], serde_json::json!([name]));
        assert!(row["model_decode_ns"].is_null());
        let stream = pivco::compress_bytes(&data, opts.with_block_size(16384)).unwrap();
        assert_eq!(row["bytes"].as_u64(), Some(stream.len() as u64), "{name}");
    }
    for row in &rows {
        let total = row["model_ns"].as_f64().unwrap();
        assert!(total.is_finite() && total > 0.);
        let ops: f64 = row["ops"]
            .as_object()
            .unwrap()
            .values()
            .map(|v| v.as_f64().unwrap())
            .sum();
        let steps: f64 = row["steps"]
            .as_object()
            .unwrap()
            .values()
            .map(|v| {
                for key in ["ns", "inst", "bytes"] {
                    let x = v[key].as_f64().unwrap();
                    assert!(x.is_finite() && x >= 0.);
                }
                v["ns"].as_f64().unwrap()
            })
            .sum();
        assert!((ops - total).abs() <= 1e-6 * total);
        assert!((steps - total).abs() <= 1e-6 * total);
        assert!(row["trees_used"].as_u64().unwrap() >= 1);
        assert!(row["root"].as_str().unwrap().starts_with("root["));
    }
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(stdout.contains("ref pha,"));
    let mut last = 0.;
    for (t, cap) in [(1, 1.01), (5, 1.05), (20, 1.2), (50, 1.5)] {
        let line = stdout
            .lines()
            .find(|l| l.starts_with(&format!("+{t}%")))
            .unwrap();
        let ratio: f64 = line.split_whitespace().nth(1).unwrap().parse().unwrap();
        assert!((1. ..=cap).contains(&ratio) && ratio >= last, "{line}");
        last = ratio;
    }
    let run = oracle()
        .arg(&input)
        .args(["--measure", "--limit", "1", "--rounds", "4"])
        .output()
        .unwrap();
    assert!(run.status.success());
    assert!(!String::from_utf8_lossy(&run.stdout).contains("+1%"));
    std::fs::remove_dir_all(dir).unwrap();
}
