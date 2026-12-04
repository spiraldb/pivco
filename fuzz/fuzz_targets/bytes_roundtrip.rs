// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#![no_main]

use libfuzzer_sys::Corpus;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| -> Corpus {
    if pivco_fuzz::bytes::bytes_roundtrip(data) {
        Corpus::Keep
    } else {
        Corpus::Reject
    }
});
