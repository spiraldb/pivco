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
