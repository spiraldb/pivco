// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Read the repository's v1 golden containers through the CPU decoder.
use pivco::{BytesView, EncodedBytes, Result};
use std::path::Path;

pub fn streams(mut check: impl FnMut(BytesView<'_>, &[u8], &Path) -> Result<()>) -> Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/golden/v1");
    let mut checked = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|ext| ext != "pvco") {
            continue;
        }
        let encoded = EncodedBytes::from_bytes(&std::fs::read(&path).unwrap())?;
        let expected = encoded.as_view().decode()?;
        check(encoded.as_view(), &expected, &path)?;
        checked += 1;
    }
    assert!(checked > 20);
    Ok(())
}
