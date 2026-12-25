// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#![cfg(feature = "cuda")]

#[path = "support/copy.rs"]
mod copy;

#[test]
fn replay_copy_graph_with_a_partial_block() {
    copy::time_copy(257, 3);
}
