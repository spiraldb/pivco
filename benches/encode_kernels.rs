// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Encode matrix: one cell per encode stage that carries real encode time.
//!
//! Each cell calls one public entry point (`accumulate_histogram`, `ByteEncoder::fit_tree`,
//! `compress_bytes_into`, `PivcoTree::from_histogram_with_options` or
//! `ByteEncoder::encode_block` with a forced tree) on a deterministic input, so one encode stage
//! dominates the measured time. A kernel change then shows in its own cell on every benchmark leg
//! instead of spread across end-to-end encode cases.
//!
//! Inputs are generated in process with the shared generators in `common` and copied to a
//! page-aligned buffer. The fit cells take real histograms instead (the first 512 KiB of
//! `silesia.dickens`, `silesia.mozilla`, `silesia.nci` and `hits.URL`, and the sampled histograms a
//! fast preset fits on that Dickens prefix and on `ref.calgary_pic`), because a synthetic histogram
//! reaches a different mix of fit functions.
//!
//! Setup checks, outside the timed region, that every encoded output round-trips, and that each
//! cell takes the path it is named for (see `BENCHMARKING.md`, "Encode matrix").

use std::fmt::Display;
use std::fmt::Formatter;

use divan::Bencher;
use divan::counter::BytesCount;
use pivco::ByteBlock;
use pivco::ByteDecoder;
use pivco::ByteEncoder;
use pivco::ByteOptions;
use pivco::BytesView;
use pivco::EncodedBytes;
use pivco::JointEffort;
use pivco::MAX_CODE_LEN;
use pivco::MAX_SYMBOLS;
use pivco::PivcoTree;
use pivco::PivcoTreeMode;

mod common;

use common::ADV_ENGINE;
use common::KIB;
use common::Rng;
use common::Root;
use common::fill;
use common::flat;
use common::leaf;
use common::node;
use common::pair_tree;
use common::root_of;

fn main() {
    divan::main();
}

// Inputs.

/// `silesia.dickens`, first 512 KiB: its 93 symbols by Huffman code length, then by frequency.
const DICKENS_ORDER: [u8; 93] = [
    32, 101, 116, 97, 111, 110, 104, 105, 114, 115, 100, 108, 117, 119, 44, 10, 13, 109, 102, 103,
    99, 121, 112, 98, 118, 46, 107, 69, 84, 75, 39, 59, 65, 72, 83, 73, 82, 45, 66, 67, 68, 78, 87,
    76, 70, 80, 120, 79, 71, 77, 113, 106, 85, 74, 33, 40, 41, 89, 122, 58, 81, 42, 63, 86, 48, 88,
    34, 49, 91, 93, 50, 57, 90, 51, 54, 47, 37, 52, 56, 131, 64, 55, 35, 53, 61, 36, 60, 62, 95,
    126, 135, 136, 138,
];

/// Number of `DICKENS_ORDER` symbols per unconstrained Huffman code length `0..=19`.
const DICKENS_LENS: [u8; 20] = [0, 0, 0, 2, 6, 4, 12, 2, 3, 11, 9, 6, 3, 6, 4, 4, 3, 6, 4, 8];

/// Dickens-shaped text: random bits decoded with Dickens' canonical Huffman code, so symbol `i`
/// of code length `l` has probability `2^-l`. Its exact histogram runs at the speed of real
/// Dickens.
fn text(n: usize) -> Vec<u8> {
    let mut r = Rng(0x51C0_2001);
    (0..n)
        .map(|_| {
            let bits = r.next();
            let (mut code, mut first, mut index) = (0u64, 0u64, 0usize);
            for (l, &count) in DICKENS_LENS.iter().enumerate().skip(1) {
                code |= (bits >> l) & 1;
                let count = u64::from(count);
                if code - first < count {
                    return DICKENS_ORDER[index + (code - first) as usize];
                }
                index += count as usize;
                first = (first + count) << 1;
                code <<= 1;
            }
            unreachable!("the code is complete")
        })
        .collect()
}

/// Uniform bytes, the shape of compressed input such as `ref.gzip_random`.
fn uniform(n: usize) -> Vec<u8> {
    let mut r = Rng(0x51C0_2003);
    (0..n).map(|_| r.next() as u8).collect()
}

/// `hits.IsRefresh` shape: 0/1, the previous value repeats with probability 0.28, so about half
/// ones (48.8% in the real column).
fn boolean(n: usize) -> Vec<u8> {
    let r = &mut Rng(0x51C0_2004);
    let mut b = 0u8;
    (0..n)
        .map(|_| {
            if !r.chance(287) {
                b ^= 1;
            }
            b
        })
        .collect()
}

/// `hits.CounterID` shape: one value, with 15 other bytes at the start.
fn constant(n: usize) -> Vec<u8> {
    let mut v = vec![21u8; n];
    for (i, b) in v.iter_mut().take(15).enumerate() {
        *b = if i < 9 { 0 } else { 3 };
    }
    v
}

/// `hits.AdvEngineID` shape (`common::ADV_ENGINE`) with `one` in the bursts.
fn bursty(n: usize, one: u8) -> Vec<u8> {
    common::bursty(&mut Rng(0x51C0_2005), n, one, ADV_ENGINE)
}

/// `n` draws of `f`, seeded by `seed`.
fn iid(n: usize, seed: u64, f: impl FnMut(&mut Rng) -> u8) -> Vec<u8> {
    common::iid(&mut Rng(seed), n, f)
}

// Real byte histograms for the fit cells, indexed by byte value.

/// `silesia.dickens`, first 512 KiB: 93 symbols.
const DICKENS_COUNTS: [u32; 256] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8937, 0, 0, 8937, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 93123, 201, 32, 2, 1, 4, 0, 1097, 189, 189, 69, 0, 8955, 769, 3013, 6, 39, 26, 13, 6, 4,
    2, 6, 3, 4, 12, 90, 1011, 1, 2, 1, 63, 3, 976, 755, 733, 724, 1589, 590, 416, 970, 894, 206,
    1232, 599, 318, 713, 455, 584, 86, 860, 934, 1524, 231, 63, 607, 35, 146, 7, 19, 0, 19, 0, 1,
    0, 30238, 5646, 8433, 19016, 49953, 8776, 8734, 27421, 23901, 264, 2499, 14063, 8855, 28670,
    29086, 5773, 289, 23631, 22542, 33989, 9601, 3328, 9238, 539, 6604, 95, 0, 0, 0, 1, 0, 0, 0, 0,
    4, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// `silesia.mozilla`, first 512 KiB: all 256 symbols.
const MOZILLA_COUNTS: [u32; 256] = [
    110_393, 2641, 1719, 2535, 2628, 1821, 1515, 1591, 2049, 1860, 1588, 1492, 1536, 1461, 1392,
    1399, 2362, 1555, 1718, 1426, 1756, 1607, 1364, 1398, 1482, 1320, 1330, 1362, 1427, 1380, 1565,
    1405, 4880, 1395, 1555, 2368, 1569, 1526, 1383, 2265, 1466, 1614, 1447, 1421, 1817, 1893, 1949,
    3053, 2251, 1711, 1637, 1522, 1784, 1750, 1644, 1805, 1500, 1355, 1413, 1373, 1978, 1426, 1443,
    1282, 1752, 1413, 1487, 1379, 1416, 1435, 1400, 1912, 1392, 1471, 1443, 1811, 1385, 1448, 1420,
    1499, 1892, 1452, 1515, 1847, 1767, 2269, 1333, 1438, 1483, 1367, 1336, 1940, 1320, 1464, 1594,
    2580, 1542, 3086, 1685, 2758, 2520, 4158, 1716, 1925, 1807, 2576, 1434, 2608, 3038, 2426, 2772,
    3369, 2350, 1376, 2909, 2702, 3534, 1730, 1540, 1550, 1938, 1550, 1500, 1685, 1395, 2182, 1373,
    1288, 2456, 1558, 1558, 1539, 1504, 1380, 1356, 1377, 1310, 1594, 1349, 1407, 1276, 1469, 1296,
    1335, 1515, 1309, 1364, 1475, 1403, 1361, 1370, 1276, 1369, 1354, 1375, 1394, 1681, 1444, 1377,
    1532, 1475, 1329, 1353, 1389, 1547, 1498, 1665, 2272, 1293, 1382, 1396, 1291, 1392, 1399, 1355,
    1370, 1510, 1357, 1387, 1694, 1746, 1522, 1350, 1502, 1546, 1374, 1873, 1404, 1382, 2052, 1382,
    1441, 1457, 1484, 1399, 1422, 1243, 1367, 1349, 1287, 1332, 1487, 1369, 1369, 1373, 1415, 1388,
    1335, 1463, 1397, 1385, 1321, 1317, 1294, 1324, 1319, 1427, 1377, 1384, 1460, 1380, 1349, 1483,
    1374, 2005, 1351, 1321, 1387, 1407, 1342, 1432, 1303, 1386, 1315, 1355, 1383, 1382, 1391, 1327,
    1303, 1641, 1389, 1275, 1428, 1443, 1271, 1329, 1677, 1392, 1351, 1272, 1293, 1356, 1331, 1606,
    2189,
];

/// `hits.URL`, first 512 KiB: 145 symbols.
const URL_COUNTS: [u32; 256] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6816, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 2815, 8, 0, 578, 0, 7966, 7365, 7, 153, 105, 6, 12, 665, 6681, 9183, 26992, 7004, 7955,
    13127, 6232, 3274, 4574, 5069, 4512, 3735, 4621, 6958, 189, 0, 8987, 0, 1444, 0, 300, 146, 359,
    973, 338, 6661, 220, 131, 732, 61, 186, 218, 348, 254, 130, 373, 84, 300, 403, 433, 353, 256,
    186, 193, 90, 56, 295, 0, 325, 0, 6507, 0, 20177, 3483, 8390, 16869, 21973, 2868, 4077, 11794,
    13762, 1273, 10994, 13271, 7668, 9016, 26285, 24841, 210, 29166, 16434, 37981, 21444, 5903,
    2506, 1992, 10300, 713, 0, 6, 6, 90, 0, 1215, 519, 1111, 596, 56, 52, 38, 128, 132, 52, 0, 382,
    435, 2, 28, 254, 4, 148, 4, 6, 100, 12, 4, 2, 0, 0, 258, 0, 51, 2, 4, 204, 12, 100, 14, 0, 14,
    4, 6, 0, 64, 0, 0, 10, 0, 2, 2, 0, 1191, 241, 455, 120, 239, 1304, 88, 273, 1092, 246, 1046,
    906, 487, 919, 1385, 408, 0, 0, 14, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 11407, 5002, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// `silesia.nci`, first 512 KiB: 53 symbols.
const NCI_COUNTS: [u32; 256] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 13415, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 273_056, 0, 0, 30, 640, 0, 0, 0, 415, 415, 0, 24, 0, 2783, 16132, 0, 129_089, 18594,
    10971, 7645, 5998, 7047, 6322, 4932, 4661, 4436, 0, 0, 581, 804, 1162, 0, 0, 263, 40, 4725,
    321, 320, 0, 18, 2964, 170, 0, 0, 160, 338, 906, 753, 2, 0, 262, 773, 0, 0, 161, 0, 0, 0, 0,
    232, 0, 232, 0, 101, 0, 163, 149, 347, 150, 480, 161, 4, 0, 0, 0, 0, 257, 0, 0, 0, 0, 0, 201,
    161, 161, 0, 161, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// The histogram that `ByteOptions::fast()` with pha fits on the first 512 KiB of
/// `silesia.dickens`: four 128 KiB segments of 256 sampled 16-byte slices, scaled, plus a count of
/// one for each byte the samples missed. 93 symbols, as in the exact histogram.
const DICKENS_SAMPLED_COUNTS: [u32; 256] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8896, 0, 0, 8800, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 92512, 128, 1, 1, 1, 1, 0, 896, 224, 192, 64, 0, 9504, 544, 2976, 1, 1, 1, 1, 32, 1, 1,
    1, 1, 1, 1, 32, 576, 1, 1, 1, 32, 1, 1152, 1024, 1088, 1024, 1600, 608, 512, 1120, 1088, 224,
    1344, 896, 288, 1024, 576, 896, 96, 960, 1248, 1536, 384, 160, 672, 32, 224, 1, 32, 0, 32, 0,
    1, 0, 31232, 5408, 8192, 18400, 47936, 7712, 8672, 28128, 24800, 128, 2592, 14016, 8832, 29472,
    28128, 6528, 256, 23552, 23904, 33152, 9280, 3136, 8224, 480, 6752, 96, 0, 0, 0, 1, 0, 0, 0, 0,
    32, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// The histogram that `ByteOptions::fast()` with pha fits on `ref.calgary_pic` (501 KiB), sampled
/// and patched the same way: 159 symbols, one of them 87%. Its sample holds 56 symbols, so the
/// preset keeps the joint Fast fit; a wide input of 512 KiB or less whose sample holds more than 64
/// symbols and a majority symbol (`hits.Robotness`) gets a plain fit on an exact histogram instead.
const CALGARY_PIC_SAMPLED_COUNTS: [u32; 256] = [
    444_840, 1872, 64, 2200, 32, 1, 32, 2861, 32, 1, 0, 1, 126, 1, 798, 4103, 94, 1, 0, 1, 1, 0, 0,
    1, 64, 32, 0, 1, 288, 1, 1454, 3546, 94, 30, 1, 32, 0, 0, 0, 32, 1, 0, 0, 0, 0, 0, 0, 1, 128,
    1, 1, 32, 0, 0, 1, 1, 219, 1, 0, 1, 939, 1, 1557, 2696, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1,
    0, 0, 32, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 96, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0,
    1, 0, 0, 1, 32, 1, 1, 1, 0, 0, 0, 1, 976, 96, 1, 1, 939, 64, 670, 1923, 2264, 123, 1, 190, 1,
    1, 1, 464, 1, 0, 0, 1, 1, 0, 62, 470, 1, 1, 0, 1, 0, 0, 0, 0, 30, 1, 0, 1, 1, 0, 64, 566, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 96, 256,
    2659, 288, 30, 566, 1, 0, 64, 750, 1, 1, 0, 1, 32, 0, 1, 894, 1, 32, 0, 0, 0, 0, 0, 0, 1, 1, 0,
    64, 1, 1, 91, 256, 2474, 622, 1, 1043, 1, 1, 1, 755, 1, 1, 0, 0, 1, 1, 1, 438, 2941, 832, 1,
    632, 1, 0, 1, 443, 2416, 1080, 1, 446, 2192, 310, 1720, 11566,
];

// Forced trees (`PivcoTree::from_bytes` opcodes); the shared builders are in `common`.

/// A tree over all 256 bytes, so the root takes the fused map-and-partition kernel. Only 0 and 2
/// occur: bytes 4..=255 fill a chain of flats that never receives a row.
fn all_bytes_tree() -> Vec<u8> {
    let mut pad = 4..=255u8;
    let [f7, f6, f5, f4, f3, f2] = [7, 6, 5, 4, 3, 2].map(|d| flat(d, false, &mut pad));
    let chain = node(f7, node(f6, node(f5, node(f4, node(f3, f2)))));
    node(fill(0, 1), node(leaf(2), node(leaf(3), chain)))
}

/// Four balanced levels over 16 leaf pairs, so each level partitions every row and keeps both
/// sides.
fn keep_both_tree() -> Vec<u8> {
    fn level(lo: u8, n: u8) -> Vec<u8> {
        if n == 1 {
            fill(2 * lo, 2 * lo + 1)
        } else {
            node(level(lo, n / 2), level(lo + n / 2, n / 2))
        }
    }
    level(0, 16)
}

/// Each level peels one leaf and keeps the rest of the rows on one side, the spine of `hits.OS`.
/// The cell keeps 80% of the rows at each level against 47% then 27% in the real column; the
/// partition kernels have no density gate, so that does not change the path.
fn keep_one_tree() -> Vec<u8> {
    fn spine(i: u8) -> Vec<u8> {
        if i == 6 {
            fill(6, 7)
        } else {
            node(leaf(i), spine(i + 1))
        }
    }
    spine(0)
}

// Cells.

#[derive(Clone, Copy)]
enum Work {
    /// `accumulate_histogram` over `chunk`-byte pieces of `data`; `claim` checks the input takes
    /// the named path.
    Histogram {
        data: fn() -> Vec<u8>,
        chunk: usize,
        claim: fn(&[u8]) -> bool,
    },
    /// `ByteEncoder::fit_tree` with `ph` options: a sampled histogram, the unseen-symbol patch
    /// and a plain Huffman fit.
    Sampled { data: fn() -> Vec<u8> },
    /// `compress_bytes_into`, `ph` with 1 KiB blocks and 4-block segments.
    Plan { data: fn() -> Vec<u8> },
    /// `PivcoTree::from_histogram_with_options` on a real histogram.
    Fit {
        counts: &'static [u32; 256],
        mode: PivcoTreeMode,
        effort: JointEffort,
    },
    /// `ByteEncoder::encode_block` of `blocks` blocks under a forced tree.
    Block {
        tree: fn() -> Vec<u8>,
        data: fn(usize) -> Vec<u8>,
        block: usize,
        blocks: usize,
        pha: bool,
        root: Root,
        /// The tree holds all 256 bytes, which enables the fused root.
        all_bytes: bool,
    },
}

#[derive(Clone, Copy)]
struct Cell {
    stage: &'static str,
    variant: &'static str,
    work: Work,
}

impl Display for Cell {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.stage, self.variant)
    }
}

const fn histogram(
    variant: &'static str,
    data: fn() -> Vec<u8>,
    chunk: usize,
    claim: fn(&[u8]) -> bool,
) -> Cell {
    Cell {
        stage: "hist",
        variant,
        work: Work::Histogram { data, chunk, claim },
    }
}

const fn fit(
    variant: &'static str,
    counts: &'static [u32; 256],
    mode: PivcoTreeMode,
    effort: JointEffort,
) -> Cell {
    Cell {
        stage: "fit",
        variant,
        work: Work::Fit {
            counts,
            mode,
            effort,
        },
    }
}

/// `blocks` is (number of blocks, block length).
#[expect(clippy::too_many_arguments)]
const fn block(
    stage: &'static str,
    variant: &'static str,
    tree: fn() -> Vec<u8>,
    data: fn(usize) -> Vec<u8>,
    blocks: (usize, usize),
    pha: bool,
    root: Root,
    all_bytes: bool,
) -> Cell {
    Cell {
        stage,
        variant,
        work: Work::Block {
            tree,
            data,
            block: blocks.1,
            blocks: blocks.0,
            pha,
            root,
            all_bytes,
        },
    }
}

/// Share of `B`-byte blocks that hold one repeated byte.
fn constant_share<const B: usize>(data: &[u8]) -> f64 {
    let (blocks, _) = data.as_chunks::<B>();
    let constant = blocks
        .iter()
        .filter(|b| b.iter().all(|&x| x == b[0]))
        .count();
    constant as f64 / blocks.len() as f64
}

/// Bytes that start on a 4 KiB page boundary, so a streaming cell's timing does not depend on
/// where the allocator placed its input.
struct PageAligned {
    buf: Vec<u8>,
    start: usize,
    len: usize,
}

fn page_aligned(data: &[u8]) -> PageAligned {
    const PAGE: usize = 4096;
    let mut buf = vec![0u8; data.len() + PAGE];
    let start = buf.as_ptr().align_offset(PAGE);
    buf[start..start + data.len()].copy_from_slice(data);
    PageAligned {
        buf,
        start,
        len: data.len(),
    }
}

impl std::ops::Deref for PageAligned {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.buf[self.start..self.start + self.len]
    }
}

/// Share of the blocks that this target's scalar histogram coalesces when constant, and the share
/// above which `hist/skewed` counts as coalescing: 256-byte blocks on non-Apple `aarch64`
/// (Graviton), 64-byte blocks elsewhere.
#[cfg(all(target_arch = "aarch64", not(target_vendor = "apple")))]
const COALESCED_SHARE: f64 = 0.04;
#[cfg(all(target_arch = "aarch64", not(target_vendor = "apple")))]
fn coalesced_share(data: &[u8]) -> f64 {
    constant_share::<256>(data)
}
#[cfg(not(all(target_arch = "aarch64", not(target_vendor = "apple"))))]
const COALESCED_SHARE: f64 = 0.4;
#[cfg(not(all(target_arch = "aarch64", not(target_vendor = "apple"))))]
fn coalesced_share(data: &[u8]) -> f64 {
    constant_share::<64>(data)
}

// BENCHMARKING.md gives each cell's reason and the patterns left out.
const CELLS: &[Cell] = &[
    // Exact histogram above 8 KiB, the largest encode stage.
    histogram(
        "dense",
        || text(256 * KIB),
        usize::MAX,
        |d| d.len() > 16 * KIB,
    ),
    // A dominant byte with 3% exceptions in bursts. x86 (AVX2 and AVX-512) counts only the
    // exceptions (`accumulate_dominant`, taken under 1/16 exceptions). NEON's scalar histogram
    // coalesces constant 256-byte blocks, only 7% of them here (real AdvEngineID: 9%), so it
    // mostly runs the plain count.
    histogram(
        "skewed",
        || bursty(256 * KIB, 2),
        usize::MAX,
        |d| {
            let exceptions = d.iter().filter(|&&b| b != d[d.len() / 2]).count();
            d.len() > 16 * KIB
                && exceptions > 0
                && 16 * exceptions < d.len()
                && coalesced_share(d) > COALESCED_SHARE
        },
    ),
    // 4 KiB pieces: the separate path for inputs of 256 B to 8 KiB, which dominates 1 KiB-block
    // encode.
    histogram(
        "short",
        || text(128 * KIB),
        4 * KIB,
        |d| d.len() % (4 * KIB) == 0,
    ),
    // 0/1 input: the boolean path, taken when the first byte is 0 or 1.
    histogram(
        "bool",
        || boolean(512 * KIB),
        usize::MAX,
        |d| d.iter().all(|&b| b <= 1),
    ),
    // Constant after a short prefix: the AVX-512 constant-suffix shortcut and the coalescer's
    // best case.
    histogram(
        "runs",
        || constant(512 * KIB),
        usize::MAX,
        |d| d[16..].iter().all(|&b| b == d[16]),
    ),
    // Sampled histogram and unseen-symbol patch, used by fast presets. Text has rare symbols the
    // sample misses, so the patch searches for them.
    Cell {
        stage: "hist",
        variant: "sampled",
        work: Work::Sampled {
            data: || text(256 * KIB),
        },
    },
    // Segment planning at 1 KiB blocks (entropy estimates per block and segment). Uniform
    // bytes, because text spends most of this cell in the histogram.
    Cell {
        stage: "plan",
        variant: "segments",
        work: Work::Plan {
            data: || uniform(64 * KIB),
        },
    },
    // Plain Huffman fit, the fit of ph and pha.
    fit(
        "huffman",
        &MOZILLA_COUNTS,
        PivcoTreeMode::Huffman,
        JointEffort::Plain,
    ),
    // Joint length and shape fit, Fast effort, on the sampled text histogram a fast preset fits.
    fit(
        "joint-fast",
        &DICKENS_SAMPLED_COUNTS,
        PivcoTreeMode::Huffman,
        JointEffort::Fast,
    ),
    // Same on a wide alphabet with one majority symbol: the majority skeleton and its cost rows,
    // which `fit/joint-fast` does not reach.
    fit(
        "joint-fast-wide",
        &CALGARY_PIC_SAMPLED_COUNTS,
        PivcoTreeMode::Huffman,
        JointEffort::Fast,
    ),
    // Joint fit, Exact effort, on text.
    fit(
        "joint-exact",
        &DICKENS_COUNTS,
        PivcoTreeMode::Huffman,
        JointEffort::Exact,
    ),
    // Exact effort over 128 symbols or more: the only cell that reaches the packed slot DP.
    fit(
        "joint-exact-wide",
        &URL_COUNTS,
        PivcoTreeMode::Huffman,
        JointEffort::Exact,
    ),
    // Order-preserving alphabetic DP, the largest stage of every op preset. Skewed text takes the
    // length-limited DP; Dickens' 93 symbols cost 2.5 ms in simulation, NCI's 53 under 1 ms.
    fit(
        "alphabetic",
        &NCI_COUNTS,
        PivcoTreeMode::OrderPreserving,
        JointEffort::Plain,
    ),
    // Fused symbol map and root partition: the tree holds all 256 bytes, 37.5% of rows go right.
    block(
        "split",
        "root",
        all_bytes_tree,
        |n| iid(n, 0x51C0_2011, |r| if r.chance(384) { 2 } else { 0 }),
        (4, 32 * KIB),
        false,
        Root::Raw,
        true,
    ),
    // Inner-node partition that keeps both sides: four balanced levels, uniform rows.
    block(
        "split",
        "two-vector",
        keep_both_tree,
        |n| iid(n, 0x51C0_2012, |r| 2 * r.below(16)),
        (2, 32 * KIB),
        false,
        Root::Raw,
        false,
    ),
    // Inner-node partition that keeps one side: each level keeps 80% of its rows.
    block(
        "split",
        "one-vector",
        keep_one_tree,
        |n| {
            iid(n, 0x51C0_2013, |r| {
                let mut i = 0u8;
                while i < 6 && r.chance(819) {
                    i += 1;
                }
                i
            })
        },
        (2, 32 * KIB),
        false,
        Root::Raw,
        false,
    ),
    // 128 node visits per 4 KiB block, most under 64 rows: per-node setup, short partitions,
    // bitmap policy and emit. Encode twin of the `kernels[node/small]` decode cell.
    block(
        "node",
        "small",
        common::small_nodes_tree,
        common::small_nodes,
        (8, 4 * KIB),
        false,
        Root::Raw,
        false,
    ),
    // Vertical flat tile packing; one source serves every depth.
    block(
        "pack",
        "v6",
        || flat(6, true, 0..=255),
        |n| iid(n, 0x51C0_2015, |r| r.below(64)),
        (4, 32 * KIB),
        false,
        Root::Flat,
        false,
    ),
    // 1 KiB blocks, 16 flat children of depth 2 to 4 with about 32 rows each: the scalar packer
    // and the scalar tails of the SIMD packers, which only short tiles reach. Encode twin of the
    // `kernels[flat/tails]` decode cell.
    block(
        "pack",
        "tails",
        common::short_tiles_tree,
        common::short_tiles,
        (32, KIB),
        false,
        Root::Raw,
        false,
    ),
    // rANS coding of a 3% root bitmap (AdvEngineID bursts) under pha.
    block(
        "rans",
        "p03",
        pair_tree,
        |n| bursty(n, 1),
        (8, 32 * KIB),
        true,
        Root::Rans,
        false,
    ),
];

// Setup checks.

fn reference_histogram(data: &[u8]) -> [u64; MAX_SYMBOLS] {
    let mut counts = [0u64; MAX_SYMBOLS];
    for &b in data {
        counts[usize::from(b)] += 1;
    }
    counts
}

/// A fitted tree is a complete code of depth at most `MAX_CODE_LEN` over every counted symbol.
fn check_fit(cell: &Cell, tree: &PivcoTree, counts: &[u64; MAX_SYMBOLS]) {
    let lens = tree.code_lens();
    let mut kraft = 0u64;
    for (s, &len) in lens.iter().enumerate() {
        assert!(len <= MAX_CODE_LEN, "{cell}: symbol {s} at depth {len}");
        assert!(
            counts[s] == 0 || len > 0,
            "{cell}: counted symbol {s} has no code"
        );
        if len > 0 {
            kraft += 1 << (MAX_CODE_LEN - len);
        }
    }
    assert_eq!(kraft, 1 << MAX_CODE_LEN, "{cell}: incomplete code");
}

#[expect(clippy::unwrap_used, reason = "benchmark setup and inputs are valid")]
fn fit_tree(counts: &[u64; MAX_SYMBOLS], mode: PivcoTreeMode, effort: JointEffort) -> PivcoTree {
    PivcoTree::from_histogram_with_options(counts, mode, true, MAX_CODE_LEN, effort, true, 32 * KIB)
        .unwrap()
}

/// Encodes every block once, decodes it back and checks its root, and checks that the container
/// keeps the forced tree for every block.
#[expect(clippy::unwrap_used, reason = "benchmark setup and inputs are valid")]
fn check_blocks(cell: &Cell, tree: &PivcoTree, input: &[u8], block: usize, pha: bool, root: Root) {
    let mut enc = ByteEncoder::with_capacity(block);
    let mut dec = ByteDecoder::new();
    let mut out = vec![0u8; block];
    let mut size = 0;
    for (b, chunk) in input.chunks(block).enumerate() {
        let (mut headers, mut body) = (Vec::new(), Vec::new());
        enc.encode_block(tree, chunk, pha, &mut headers, &mut body)
            .unwrap();
        size += headers.len() + body.len();
        assert!(
            root_of(&headers) == Some(root),
            "{cell}: block {b} has the wrong root marker"
        );
        let encoded = ByteBlock {
            headers: &headers,
            body: &body,
        };
        dec.decode_block(tree, encoded, chunk.len(), &mut out[..chunk.len()])
            .unwrap();
        assert!(out[..chunk.len()] == *chunk, "{cell}: block {b} round trip");
    }
    assert!(size < input.len(), "{cell}: encoding does not compress");
    let opts = ByteOptions::ph()
        .with_pha(pha)
        .with_block_size(block)
        .with_segment_blocks(0);
    let encoded = EncodedBytes::encode_with_tree(input, tree.clone(), opts).unwrap();
    let view = encoded.as_view();
    for b in 0..view.num_blocks() {
        assert!(!view.block_is_raw(b), "{cell}: block {b} is stored raw");
    }
}

#[divan::bench(args = CELLS, name = concat!("encode_kernels", env!("PIVCO_BENCH_SUFFIX")))]
#[expect(clippy::unwrap_used, reason = "benchmark setup and inputs are valid")]
fn encode_kernels(bencher: Bencher, cell: &Cell) {
    match cell.work {
        Work::Histogram { data, chunk, claim } => {
            let input = page_aligned(&data());
            assert!(claim(&input), "{cell}: input does not take the named path");
            let mut counts = [0u64; MAX_SYMBOLS];
            for piece in input.chunks(chunk) {
                pivco::accumulate_histogram(piece, &mut counts);
            }
            assert!(counts == reference_histogram(&input), "{cell}: histogram");
            bencher
                .counter(BytesCount::new(input.len()))
                .bench_local(|| {
                    let mut counts = [0u64; MAX_SYMBOLS];
                    for piece in divan::black_box(&*input).chunks(chunk) {
                        pivco::accumulate_histogram(piece, &mut counts);
                    }
                    counts
                });
        }
        Work::Sampled { data } => {
            let input = page_aligned(&data());
            let tree = ByteEncoder::fit_tree(&input, ByteOptions::ph(), false).unwrap();
            // The patch gives every byte of the input a code, including bytes the sample missed.
            let lens = tree.code_lens();
            let counts = reference_histogram(&input);
            assert!(
                (0..MAX_SYMBOLS).all(|s| counts[s] == 0 || lens[s] > 0),
                "{cell}: an input byte has no code"
            );
            // The unseen-byte scan runs whenever fewer than 256 distinct bytes occur.
            assert!(
                counts.contains(&0),
                "{cell}: every byte occurs, so the unseen-byte scan is skipped"
            );
            bencher
                .counter(BytesCount::new(input.len()))
                .bench_local(|| {
                    ByteEncoder::fit_tree(divan::black_box(&*input), ByteOptions::ph(), false)
                        .unwrap()
                });
        }
        Work::Plan { data } => {
            let input = page_aligned(&data());
            let opts = ByteOptions::ph()
                .with_block_size(KIB)
                .with_segment_blocks(4);
            let mut out = Vec::new();
            pivco::compress_bytes_into(&input, opts, &mut out).unwrap();
            assert!(
                pivco::decompress_bytes(&out).unwrap() == *input,
                "{cell}: round trip"
            );
            let mut trees = Vec::new();
            let view = BytesView::parse(&out, &mut trees).unwrap();
            assert_eq!(view.num_blocks(), input.len() / KIB, "{cell}");
            // Uniform bytes cannot clear the coding gate, so every block is a raw copy under one
            // tree: the cell times the per-segment estimates, not block encoding or tree switching.
            assert!(
                (0..view.num_blocks()).all(|b| view.block_is_raw(b)),
                "{cell}: a block was encoded"
            );
            assert_eq!(trees.len(), 1, "{cell}: planning switched trees");
            bencher
                .counter(BytesCount::new(input.len()))
                .bench_local(|| {
                    out.clear();
                    pivco::compress_bytes_into(divan::black_box(&*input), opts, &mut out).unwrap();
                });
        }
        Work::Fit {
            counts,
            mode,
            effort,
        } => {
            let counts: [u64; MAX_SYMBOLS] = counts.map(u64::from);
            let tree = fit_tree(&counts, mode, effort);
            check_fit(cell, &tree, &counts);
            // The Fast fit takes the majority skeleton only when one symbol holds half the weight.
            let total: u64 = counts.iter().sum();
            let majority = counts.iter().any(|&c| 2 * c >= total);
            match cell.variant {
                "joint-fast" => assert!(!majority, "{cell}: majority symbol"),
                "joint-fast-wide" => assert!(majority, "{cell}: no majority symbol"),
                _ => {}
            }
            if cell.variant == "joint-exact-wide" {
                let symbols = counts.iter().filter(|&&c| c > 0).count();
                assert!(
                    symbols >= 128,
                    "{cell}: the packed slot DP needs 128 symbols"
                );
            }
            if mode == PivcoTreeMode::OrderPreserving {
                assert!(
                    tree.rank_to_sym().is_sorted(),
                    "{cell}: leaves out of byte order"
                );
            }
            if effort != JointEffort::Plain {
                let plain = fit_tree(&counts, mode, JointEffort::Plain);
                assert!(
                    tree.to_bytes() != plain.to_bytes(),
                    "{cell}: the joint fit returned the plain tree"
                );
            }
            bencher.bench_local(|| fit_tree(divan::black_box(&counts), mode, effort));
        }
        Work::Block {
            tree,
            data,
            block,
            blocks,
            pha,
            root,
            all_bytes,
        } => {
            let tree = PivcoTree::from_bytes(&tree()).unwrap();
            assert_eq!(tree.rank_to_sym().len() == 256, all_bytes, "{cell}");
            let input = page_aligned(&data(block * blocks));
            check_blocks(cell, &tree, &input, block, pha, root);
            let mut enc = ByteEncoder::with_capacity(block);
            let (mut headers, mut body) = (Vec::new(), Vec::new());
            let mut encode_all = || {
                headers.clear();
                body.clear();
                for chunk in divan::black_box(&*input).chunks(block) {
                    enc.encode_block(&tree, chunk, pha, &mut headers, &mut body)
                        .unwrap();
                }
                divan::black_box((&headers, &body));
            };
            // Simulation measures one iteration: grow the buffers first, so it is not charged
            // for their first growth.
            encode_all();
            bencher
                .counter(BytesCount::new(input.len()))
                .bench_local(encode_all);
        }
    }
}
