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
    let file = dir.join("frontier.tsv");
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
    assert!(rows.starts_with("natural\tfull\t"));
    for row in rows.lines() {
        let wire = row.split('\t').nth(6).unwrap();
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
    let trees = dir.join("trees.tsv");
    let times = dir.join("times.tsv");
    std::fs::write(&input, b"abbcccccdddddddd".repeat(1024)).unwrap();
    let invalid = oracle()
        .arg(&input)
        .args(["--measure", "--rounds", "6"])
        .output()
        .unwrap();
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("multiple of four"));
    std::fs::write(&trees, "invalid\t+f\n").unwrap();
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
    let original = std::fs::read_to_string(&trees).unwrap();
    std::fs::write(&trees, format!("{original}{}", original.to_uppercase())).unwrap();
    let run = oracle()
        .arg(&input)
        .args(["--measure", "--rounds", "4", "--trees"])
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
    assert!(raw.contains("fast") && raw.contains("exact"));
    assert!(!raw.contains("candidate,candidate"));
    for line in raw.lines() {
        assert_eq!(line.split('\t').count(), 8);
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
fn screen_streams_match_real_sizes() {
    let dir = std::env::temp_dir().join(format!("pivco-screen-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let input = dir.join("input");
    let trees = dir.join("trees.tsv");
    let output = dir.join("screen.tsv");
    let data = b"abbcccccdddddddd".repeat(1500);
    std::fs::write(&input, &data).unwrap();
    std::fs::write(&trees, "h\t0261626364\nv\t1261626364\n").unwrap();
    let result = oracle()
        .arg(&input)
        .args(["--screen", "--trees"])
        .arg(&trees)
        .arg("-o")
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let scores = std::fs::read_to_string(&output).unwrap();
    assert_eq!(scores.lines().count(), 2);
    for (line, tag) in scores.lines().zip([2, 18]) {
        let fields: Vec<_> = line.split('\t').collect();
        assert_eq!(fields[0], format!("{tag:02x}61626364"));
        let tree = pivco::PivcoTree::from_bytes(&[tag, 97, 98, 99, 100]).unwrap();
        let mut buf = Vec::new();
        pivco::ByteEncoder::new()
            .compress_with_tree_into(
                &data,
                &tree,
                pivco::ByteOptions::ph()
                    .with_joint_effort(pivco::JointEffort::Exact)
                    .with_pha(true)
                    .with_block_size(16384)
                    .with_segment_blocks(0),
                &mut buf,
            )
            .unwrap();
        assert_eq!(fields[1].parse::<usize>().unwrap(), buf.len());
        assert!(fields[2].parse::<f64>().unwrap() > 0.);
    }
    std::fs::remove_dir_all(dir).unwrap();
}
