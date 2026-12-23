// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use super::{Op, Target};

// [encode, decode] in ns per unit of work. Fit nonnegative coefficients
// jointly against warm checked-block times, one direction and machine at a
// time. Server profiles used PH and PHA trees over 28 byte corpora (six
// held out), with AVX2 and AVX-512 measured separately on a Xeon 6975P-C.
// For AVX2 vertical decode, isolate each width on 16 KiB flat roots. Take
// the median of eight runs, subtract setup and memory costs, then divide
// by the instruction budget. Validate on split trees separately.
// A zero pair marks a kernel unavailable on that backend.
// Map decode (0.10000 on every target) and, on NEON and AVX-512, the
// Vertical(4) and wider pairs, which repeat Vertical(2), look like placeholders
// rather than fits. Refit after changing a kernel, from measured decode times
// such as the tree oracle's, and check that held-out rankings improve.
#[rustfmt::skip]
pub(super) fn kernel(target: Target, op: Op) -> [f64; 2] {
    //                     NEON                 AVX2                  AVX-512
    let table = match op {
        Op::Block         => [[0.03837, 0.08877], [0.02236, 0.07117], [0.00500, 0.10895]],
        Op::Copy          => [[0.04550, 0.06186], [0.05356, 0.04218], [0.02993, 0.05897]],
        Op::Fill          => [[0.10000, 0.06957], [0.10000, 0.06164], [0.10000, 0.07218]],
        Op::Flat(2)       => [[0.07025, 0.07187], [0.10900, 0.07915], [0.11994, 0.10964]],
        Op::Flat(3)       => [[0.08123, 0.07667], [0.09718, 0.10023], [0.10481, 0.09761]],
        Op::Flat(4)       => [[0.10312, 0.08391], [0.10922, 0.08620], [0.12482, 0.09754]],
        Op::Flat(5)       => [[0.09799, 0.08231], [0.11173, 0.10527], [0.10571, 0.10217]],
        Op::Flat(6)       => [[0.09203, 0.08301], [0.10770, 0.11405], [0.11012, 0.10537]],
        Op::Flat(_)       => [[0.10273, 0.10241], [0.13469, 0.14530], [0.09436, 0.10944]],
        Op::Fused4        => [[0.00000, 0.00000], [0.00000, 0.00000], [0.10000, 0.11429]],
        Op::Map           => [[0.07903, 0.10000], [0.14295, 0.10000], [0.08929, 0.10000]],
        Op::Node          => [[0.24066, 0.08832], [0.21994, 0.17026], [0.19423, 0.13573]],
        Op::OneVector     => [[0.09568, 0.06073], [0.11519, 0.07179], [0.10065, 0.11928]],
        Op::Pair          => [[0.07083, 0.07106], [0.05937, 0.08267], [0.05118, 0.10187]],
        Op::Rans          => [[0.11955, 0.13416], [0.13989, 0.20270], [0.25089, 0.28453]],
        Op::RawBitmap     => [[0.10405, 0.10000], [0.10069, 0.10000], [0.11334, 0.10000]],
        Op::Sparse        => [[0.10201, 0.10643], [0.09543, 0.10472], [0.09848, 0.11183]],
        Op::SparseMerge   => [[0.10000, 0.10883], [0.10000, 0.06336], [0.00000, 0.00000]],
        Op::Tail          => [[0.07231, 0.08554], [0.10554, 0.12648], [0.05684, 0.10000]],
        Op::TwoVectors    => [[0.08106, 0.04163], [0.08728, 0.04860], [0.11796, 0.09549]],
        Op::Vertical(2)   => [[0.08559, 0.05669], [0.09518, 0.08842], [0.08602, 0.08919]],
        Op::Vertical(3)   => [[0.07628, 0.06381], [0.09124, 0.05442], [0.11361, 0.09156]],
        Op::Vertical(4)   => [[0.08559, 0.05669], [0.09518, 0.09361], [0.08602, 0.08919]],
        Op::Vertical(5)   => [[0.08559, 0.05669], [0.09518, 0.07483], [0.08602, 0.08919]],
        Op::Vertical(6)   => [[0.08559, 0.05669], [0.09518, 0.09451], [0.08602, 0.08919]],
        Op::Vertical(_)   => [[0.08559, 0.05669], [0.09518, 0.09716], [0.08602, 0.08919]],
    };
    match target {
        Target::Neon => table[0],
        Target::Avx2 => table[1],
        Target::Avx512 => table[2],
    }
}

// Logical traffic and bytes beyond the effective L1 budget, in ns/byte.
pub(super) fn memory(target: Target) -> ([f64; 2], [f64; 2]) {
    match target {
        Target::Neon => ([0.00120, 0.00030], [0.00988, 0.00921]),
        Target::Avx2 => ([0.00030, 0.00078], [0.00297, 0.00490]),
        Target::Avx512 => ([0.00269, 0.00128], [0.01544, 0.00931]),
    }
}
