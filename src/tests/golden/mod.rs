// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Golden files: byte containers checked into `tests/golden/`, which every read path must decode
//! to their inputs.
//!
//! While a version is unstable (`frozen: None`) its files are snapshots: a failure here means a
//! change altered the wire format, which is a bug unless the change meant to, in which case the
//! same pull request regenerates the files with `PIVCO_BLESS=force`. Once a version is frozen its
//! files never change. See `tests/golden/README.md`.
//!
//! Each [`Case`] pairs a file with the input it decodes to and the recipe that wrote it. Natural
//! cases come from the encoder; forced cases from the [reference writer](refwriter), for
//! encodings the encoder never chooses. Together they cover every opcode, bitmap marker and
//! feature of the version, which [`golden_files_cover_the_format`] checks.
//!
//! To add a case, append it to its version's `CASES` and write its file with the ignored
//! `bless` test (see `tests/golden/README.md`).

mod refwriter;

/// A [`Case`] whose file is `tests/golden/v1/<name>.pvco`. With `--cfg pivco_bless` the file is
/// not read, so that a new case compiles before its file exists.
macro_rules! case {
    ($kind:ident, $name:literal, $about:literal, $input:ident, $build:ident) => {
        $crate::tests::golden::Case {
            kind: $crate::tests::golden::Kind::$kind,
            name: $name,
            about: $about,
            #[cfg(not(pivco_bless))]
            bytes: include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/golden/v1/",
                $name,
                ".pvco"
            )),
            #[cfg(pivco_bless)]
            bytes: &[],
            input: $input,
            build: $build,
        }
    };
}

mod v1;

use alloc::collections::BTreeMap;
use alloc::collections::BTreeSet;
use alloc::vec;
use alloc::vec::Vec;

use self::refwriter::Block;
use self::refwriter::Choice;
use self::refwriter::Node;
use self::refwriter::gcd;
#[cfg(not(pivco_bless))]
use super::with_each_simd_level;
#[cfg(not(pivco_bless))]
use crate::BitmapMarker;
use crate::ByteDecoder;
use crate::ByteEncoder;
use crate::BytePredicate;
use crate::BytesView;
use crate::ContainerHeader;
use crate::EncodedBytes;
use crate::FormatVersion;
use crate::PivcoTree;
use crate::Result;
use crate::TreeOpcode;
use crate::decompress_bytes;
use crate::decompressed_len;
use crate::inspect::Field;
use crate::inspect::NodeRef;
use crate::inspect::inspect_bytes;

/// How a golden file was written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// By the encoder. Its output may change, so the file is never compared with a rerun.
    Natural,
    /// By the reference writer, which must reproduce the file exactly.
    Forced,
}

/// One golden file.
pub(super) struct Case {
    #[cfg_attr(
        pivco_bless,
        expect(dead_code, reason = "only the golden file tests use it")
    )]
    pub kind: Kind,
    /// File stem.
    pub name: &'static str,
    /// What the file is for.
    pub about: &'static str,
    /// The file.
    pub bytes: &'static [u8],
    /// The bytes it decodes to.
    pub input: fn() -> Vec<u8>,
    /// Writes the file from its input.
    pub build: fn(&[u8]) -> Result<Vec<u8>>,
}

/// The golden files of one format version.
struct Corpus {
    version: FormatVersion,
    /// Directory under `tests/golden/`.
    dir: &'static str,
    cases: &'static [Case],
    /// `None` while the format is unstable, when `PIVCO_BLESS=force` may rewrite the files.
    /// Freezing a version records each file's [`checksum`] here: from then on its files never
    /// change, and the bless test refuses to write them.
    frozen: Option<&'static [(&'static str, u64)]>,
}

const VERSIONS: [Corpus; 1] = [Corpus {
    version: FormatVersion::V1,
    dir: "v1",
    cases: v1::CASES,
    frozen: None,
}];

/// FNV-1a over `bytes`, the checksum a frozen version records for each file.
fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xCBF2_9CE4_8422_2325, |hash, &b| {
        (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3)
    })
}

// Blessing compiles the cases without their files, and so without the tests that read them: the
// items only those tests use expect `dead_code` then.

/// Most bytes one golden file may take, and all of them together: they are in every checkout.
#[cfg_attr(
    pivco_bless,
    expect(dead_code, reason = "only the golden file tests use it")
)]
const FILE_BUDGET: usize = 16 * 1024;
#[cfg_attr(
    pivco_bless,
    expect(dead_code, reason = "only the golden file tests use it")
)]
const TOTAL_BUDGET: usize = 64 * 1024;

/// Runs `check` on every case, naming the case that failed.
#[cfg_attr(
    pivco_bless,
    expect(dead_code, reason = "only the golden file tests use it")
)]
fn each_case(check: impl Fn(FormatVersion, &Case) -> Result<()>) {
    for v in &VERSIONS {
        for case in v.cases {
            if let Err(error) = check(v.version, case) {
                panic!(
                    "golden file {} ({}): {error:?}. If the wire format change is deliberate and \
                     the version is not frozen, regenerate the files: see tests/golden/README.md",
                    case.name, case.about
                );
            }
        }
    }
}

#[cfg(not(pivco_bless))]
#[test]
#[cfg_attr(
    miri,
    ignore = "too slow under Miri; `golden_files_decode_under_miri` runs instead"
)]
fn golden_files_decode_through_every_read_path() {
    each_case(|version, case| {
        let input = (case.input)();
        with_each_simd_level(|| check_reads(version, case.bytes, &input))
    });
}

#[cfg(all(feature = "gpu", not(pivco_bless)))]
#[test]
fn gpu_plans_cover_golden_views() {
    each_case(|_, case| {
        let encoded = EncodedBytes::from_bytes(case.bytes)?;
        let full = encoded.as_view();
        for start in [0, full.num_blocks() / 2] {
            let view = full.slice_blocks(start..full.num_blocks())?;
            let plan = crate::gpu::DecodePlan::new(view)?;
            let mut tiles = plan.tiles;
            tiles.extend(plan.shallow_tiles);
            tiles.sort_unstable_by_key(|tile| tile.out);
            let mut out = 0;
            for tile in tiles {
                assert_eq!(tile.out as usize, out);
                let block = out / view.block_size();
                assert_eq!(tile.pos as usize, out % view.block_size());
                let remaining = view.block_len(block) - tile.pos as usize;
                assert_eq!(tile.n as usize, remaining.min(1024));
                if view.block_is_raw(block) {
                    let node = plan.nodes[tile.root as usize];
                    assert_eq!(node.kind, 9);
                    let src = node.src as usize;
                    let body = view.block(block).body;
                    assert_eq!(&full.bodies()[src..src + body.len()], body);
                }
                out += tile.n as usize;
            }
            assert_eq!(out, view.len());
            let mut words = 0;
            for index in plan.bitmaps {
                let node = plan.nodes[index as usize];
                assert_eq!(node.rank, words);
                words += node.n.div_ceil(32);
            }
            assert_eq!(words, plan.words);
        }
        Ok(())
    });
}

/// The cases Miri decodes, in about a minute: every bitmap marker kind, a flipped rANS table,
/// vertical tiles of every depth, segment trees and raw blocks.
/// [`miri_cases_cover_every_kind_of_payload`] checks that they still do.
#[cfg_attr(
    pivco_bless,
    expect(dead_code, reason = "only the golden file tests use it")
)]
const MIRI_CASES: [&str; 7] = [
    "block_size_1",
    "raw_mixed",
    "segment_trees_forced",
    "mixed_h_v",
    "flat_roots_vertical",
    "bitmap_markers",
    "rans_edges",
];

#[cfg(all(not(pivco_bless), miri))]
#[test]
fn golden_files_decode_under_miri() {
    each_case(|_, case| {
        if MIRI_CASES.contains(&case.name) {
            let input = (case.input)();
            with_each_simd_level(|| {
                assert_eq!(decompress_bytes(case.bytes)?, input);
                Ok(())
            })?;
        }
        Ok(())
    });
}

#[cfg(not(pivco_bless))]
#[test]
#[cfg_attr(miri, ignore = "checks the case list, not memory safety")]
fn miri_cases_cover_every_kind_of_payload() {
    let mut seen = Seen::default();
    for case in v1::CASES.iter().filter(|c| MIRI_CASES.contains(&c.name)) {
        seen.record(case);
    }
    for marker in [
        BitmapMarker::Raw,
        BitmapMarker::AllZero,
        BitmapMarker::AllOne,
        BitmapMarker::SparseOnes,
        BitmapMarker::SparseZeros,
    ] {
        assert!(seen.markers.contains(&marker.to_byte()), "{marker:?}");
    }
    assert!(seen.markers.iter().any(|&m| m & 0xC0 == 0x80), "rANS");
    assert!(
        seen.markers.iter().any(|&m| m & 0xC0 == 0xC0),
        "flipped rANS"
    );
    for depth in 2..=7 {
        assert_eq!(
            seen.vertical.get(&depth),
            Some(&(true, true)),
            "vertical depth {depth}"
        );
    }
    for field in ["raw block", "block tree"] {
        assert!(seen.fields.contains(field), "{field}");
    }
}

/// Reads `bytes` every way the crate offers and compares each answer with `input`.
#[cfg_attr(
    pivco_bless,
    expect(dead_code, reason = "only the golden file tests use it")
)]
fn check_reads(version: FormatVersion, bytes: &[u8], input: &[u8]) -> Result<()> {
    let len = input.len();
    assert_eq!(ContainerHeader::parse(bytes)?.version, version);
    assert_eq!(decompressed_len(bytes)?, len);
    assert_eq!(decompress_bytes(bytes)?, input);
    let mut out = vec![0; len];
    assert_eq!(ByteDecoder::new().decompress_into(bytes, &mut out)?, len);
    assert_eq!(out, input);

    let owned = EncodedBytes::from_bytes(bytes)?;
    assert_eq!(owned.decode()?, input);
    assert_eq!(
        owned.to_bytes()?,
        bytes,
        "re-serializing changed the container"
    );

    let mut trees = Vec::new();
    let view = BytesView::parse(bytes, &mut trees)?;
    assert!(view.version() <= version);
    check_view(&view, input)?;

    // A host such as Vortex stores the trees and buffers apart, at addresses and alignments of
    // its own, and builds the view from them.
    let trees = owned
        .trees()
        .iter()
        .map(|tree| PivcoTree::from_bytes(&tree.to_bytes()))
        .collect::<Result<Vec<_>>>()?;
    let [block_trees, offsets, headers, bodies] = [
        owned.block_trees_le(),
        owned.block_offsets_le(),
        owned.headers(),
        owned.bodies(),
    ]
    .map(misaligned);
    let parts = BytesView::try_new(
        len,
        owned.as_view().block_size(),
        &trees,
        &block_trees[1..],
        &offsets[1..],
        &headers[1..],
        &bodies[1..],
    )?;
    assert!(parts.version() <= version);
    check_view(&parts, input)?;

    // A view of later blocks starts its directory at a non-zero offset.
    let blocks = view.num_blocks();
    let block_size = view.block_size();
    if blocks >= 2 {
        check_view(&view.slice_blocks(1..blocks)?, &input[block_size..])?;
        let end = (2 * block_size).min(len);
        check_view(&view.slice_blocks(1..2)?, &input[block_size..end])?;
    }
    Ok(())
}

/// Whether a byte satisfies a predicate against a value.
type Holds = fn(u8, u8) -> bool;

/// A copy of `bytes` from index 1, so that `&copy[1..]` starts one byte past an allocation.
fn misaligned(bytes: &[u8]) -> Vec<u8> {
    let mut copy = Vec::with_capacity(bytes.len() + 1);
    copy.push(0xA5);
    copy.extend_from_slice(bytes);
    copy
}

fn check_view(view: &BytesView<'_>, input: &[u8]) -> Result<()> {
    let len = input.len();
    assert_eq!(view.len(), len);
    assert_eq!(view.decode()?, input);

    let block_size = view.block_size();
    let mut ranges = vec![(0, len), (len / 3, len - len / 3), (len, len)];
    if len > block_size {
        ranges.push((block_size - 1, block_size + 1));
    }
    for (start, end) in ranges {
        assert_eq!(
            view.decode_range(start, end)?,
            &input[start..end],
            "range {start}..{end}"
        );
    }

    let step = if cfg!(miri) { len / 7 } else { len / 211 }.max(1);
    let positions = (0..len)
        .step_by(step)
        .chain((block_size..len).step_by(block_size))
        .chain(len.checked_sub(1));
    for i in positions {
        assert_eq!(view.get(i)?, input[i], "get({i})");
    }

    // Symbols at both ends, the most common one, and a byte the stream never holds.
    let mut counts = [0usize; 256];
    for &b in input {
        counts[usize::from(b)] += 1;
    }
    let mut probes: Vec<u8> = input
        .first()
        .into_iter()
        .chain(input.last())
        .copied()
        .collect();
    probes.extend((0..=255u8).max_by_key(|&b| counts[usize::from(b)]));
    probes.extend((0..=255u8).find(|&b| counts[usize::from(b)] == 0));
    let ordered = view.trees().iter().all(PivcoTree::is_order_preserving);
    for &v in &probes {
        let mut preds: Vec<(BytePredicate, Holds)> = vec![
            (BytePredicate::Eq(v), |b, v| b == v),
            (BytePredicate::NotEq(v), |b, v| b != v),
        ];
        if ordered {
            preds.extend([
                (BytePredicate::Lt(v), (|b, v| b < v) as Holds),
                (BytePredicate::Lte(v), |b, v| b <= v),
                (BytePredicate::Gt(v), |b, v| b > v),
                (BytePredicate::Gte(v), |b, v| b >= v),
            ]);
        }
        for (pred, holds) in preds {
            let mut expected = vec![0u8; len.div_ceil(8)];
            for (i, &b) in input.iter().enumerate() {
                expected[i / 8] |= u8::from(holds(b, v)) << (i % 8);
            }
            assert_eq!(view.evaluate_predicate(pred)?, expected, "{pred:?}");
        }
    }
    Ok(())
}

/// Forced files come from the reference writer, which must still write them byte for byte.
/// Natural files are allowed to differ from what today's encoder writes.
#[cfg(not(pivco_bless))]
#[test]
#[cfg_attr(miri, ignore = "runs the reference writer, which Miri need not check")]
fn forced_golden_files_regenerate() {
    each_case(|_, case| {
        if case.kind == Kind::Forced {
            let rebuilt = (case.build)(&(case.input)())?;
            assert!(
                rebuilt == case.bytes,
                "the reference writer no longer writes this file"
            );
        }
        Ok(())
    });
}

/// Every opcode, marker and feature of each version is in one of its golden files, along with
/// the optional fields and pads, and vertical flat nodes with whole tiles and with tails.
#[cfg(not(pivco_bless))]
#[test]
#[cfg_attr(
    miri,
    ignore = "decodes every file once more; the decode test covers miri"
)]
fn golden_files_cover_the_format() {
    for v in &VERSIONS {
        let mut seen = Seen::default();
        for case in v.cases {
            seen.record(case);
        }
        seen.check(v.version);
    }
}

#[cfg_attr(
    pivco_bless,
    expect(dead_code, reason = "only the golden file tests use it")
)]
#[derive(Default)]
struct Seen {
    opcodes: BTreeSet<u8>,
    markers: BTreeSet<u8>,
    features: BTreeSet<u64>,
    fields: BTreeSet<&'static str>,
    sparse_pads: BTreeSet<usize>,
    rans_pads: BTreeSet<usize>,
    block_pads: BTreeSet<usize>,
    /// For each vertical depth, whether a node held whole tiles, and whether it held a tail.
    vertical: BTreeMap<u8, (bool, bool)>,
    empty: bool,
    block_sizes: BTreeSet<usize>,
}

impl Seen {
    #[cfg_attr(
        pivco_bless,
        expect(dead_code, reason = "only the golden file tests use it")
    )]
    fn record(&mut self, case: &Case) {
        let layout = inspect_bytes(case.bytes);
        assert!(layout.error.is_none(), "{}: {:?}", case.name, layout.error);
        // The opcode of each (tree, node).
        let mut nodes: BTreeMap<(u16, u16), TreeOpcode> = BTreeMap::new();
        // Trees with a leaf under an internal node.
        let mut leaf_trees = BTreeSet::new();
        let mut rans_body = BTreeMap::new();
        for region in &layout.regions {
            let len = region.end - region.start;
            match region.field {
                Field::TreeOpcode { node, opcode, .. } => match (node, region.tree) {
                    (NodeRef::Node(i), Some(t)) => {
                        nodes.insert((t, i), opcode);
                    }
                    (NodeRef::Leaf(_), Some(t)) => {
                        leaf_trees.insert(t);
                    }
                    _ => {}
                },
                Field::BitmapMarker(marker) => {
                    self.markers.insert(marker.to_byte());
                }
                Field::Features(features) => {
                    for bit in 0..64 {
                        if features.bits() & 1 << bit != 0 {
                            self.features.insert(1 << bit);
                        }
                    }
                }
                Field::BlockSize(size) => {
                    self.block_sizes.insert(usize::from(size));
                }
                Field::Len(0) => self.empty = true,
                Field::NRight(_) => {
                    self.fields.insert("n_right");
                }
                Field::SparseCount(_) => {
                    self.fields.insert("sparse count");
                }
                Field::SparsePad => {
                    self.sparse_pads.insert(len);
                }
                Field::RansPad => {
                    self.rans_pads.insert(len);
                }
                // A rANS bitmap without a pad region has a pad of 0.
                Field::RansCodedLen(_) => {
                    rans_body.insert((region.block, region.node), 0);
                }
                Field::BlockPad => {
                    self.block_pads.insert(len);
                }
                Field::OffsetsPad => {
                    self.fields.insert("offsets pad");
                }
                Field::RawBlock => {
                    self.fields.insert("raw block");
                }
                Field::BlockTree { .. } => {
                    self.fields.insert("block tree");
                }
                _ => {}
            }
        }
        let padded = layout
            .regions
            .iter()
            .filter(|r| r.field == Field::RansPad)
            .map(|r| (r.block, r.node))
            .collect::<BTreeSet<_>>();
        if rans_body.keys().any(|k| !padded.contains(k)) {
            self.rans_pads.insert(0);
        }
        // An opcode counts only if its node holds values in some block. A leaf under an
        // internal node is never visited itself, so it counts when its tree's root is.
        for block in &layout.blocks {
            if leaf_trees.contains(&block.tree) && !block.visits.is_empty() {
                self.opcodes.insert(TreeOpcode::Leaf.to_byte());
            }
            for visit in &block.visits {
                if let Some(opcode) = nodes.get(&(block.tree, visit.node)) {
                    self.opcodes.insert(opcode.to_byte());
                }
                if let Some(TreeOpcode::VerticalFlat { depth }) =
                    nodes.get(&(block.tree, visit.node))
                {
                    let tile = 64 * 8 / gcd(8, usize::from(*depth));
                    let entry = self.vertical.entry(*depth).or_default();
                    entry.0 |= visit.n >= tile;
                    entry.1 |= visit.n % tile != 0;
                }
            }
        }
    }

    /// Checks that the files of `version` hold every value it and earlier versions list.
    #[cfg_attr(
        pivco_bless,
        expect(dead_code, reason = "only the golden file tests use it")
    )]
    fn check(&self, version: FormatVersion) {
        let upto = || FormatVersion::ALL.iter().filter(move |&&v| v <= version);
        let opcodes: BTreeSet<u8> = upto()
            .flat_map(|v| v.tree_opcodes())
            .map(|op| op.to_byte())
            .collect();
        let missing: Vec<_> = opcodes.difference(&self.opcodes).collect();
        assert!(missing.is_empty(), "opcodes missing: {missing:02x?}");
        let markers: BTreeSet<u8> = upto()
            .flat_map(|v| v.bitmap_markers())
            .map(|m| m.to_byte())
            .collect();
        let missing: Vec<_> = markers.difference(&self.markers).collect();
        assert!(missing.is_empty(), "markers missing: {missing:02x?}");
        let features = version.features();
        for bit in 0..64 {
            let feature = 1u64 << bit;
            if features.bits() & feature != 0 {
                assert!(
                    self.features.contains(&feature),
                    "feature {feature:#x} missing"
                );
            }
        }
        for field in [
            "n_right",
            "sparse count",
            "offsets pad",
            "raw block",
            "block tree",
        ] {
            assert!(self.fields.contains(field), "{field} missing");
        }
        assert_eq!(self.sparse_pads, BTreeSet::from([1]), "sparse pads");
        assert_eq!(self.rans_pads, BTreeSet::from([0, 1, 2, 3]), "rANS pads");
        assert_eq!(self.block_pads, BTreeSet::from([1, 2, 3]), "block pads");
        for depth in 2..=7 {
            assert_eq!(
                self.vertical.get(&depth),
                Some(&(true, true)),
                "vertical depth {depth}"
            );
        }
        assert!(self.empty, "empty stream missing");
        for size in [
            1,
            crate::DEFAULT_BYTE_BLOCK_SIZE,
            crate::MAX_BYTE_BLOCK_SIZE,
        ] {
            assert!(
                self.block_sizes.contains(&size),
                "block size {size} missing"
            );
        }
    }
}

#[cfg(not(pivco_bless))]
#[test]
fn golden_files_stay_small() {
    each_case(|_, case| {
        assert!(
            case.bytes.len() >= ContainerHeader::BYTES,
            "not a container"
        );
        assert!(
            case.bytes.len() <= FILE_BUDGET,
            "{} bytes",
            case.bytes.len()
        );
        Ok(())
    });
    let total: usize = VERSIONS
        .iter()
        .flat_map(|v| v.cases)
        .map(|c| c.bytes.len())
        .sum();
    assert!(total <= TOTAL_BUDGET, "{total} bytes of golden files");
}

/// The README lists every case, and every file in a version's directory is a case.
#[cfg(all(not(pivco_bless), feature = "std", not(miri)))]
#[test]
fn golden_files_are_listed() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
    let readme = std::fs::read_to_string(dir.join("README.md")).unwrap();
    for Corpus {
        dir: name, cases, ..
    } in VERSIONS
    {
        let mut files: Vec<_> = std::fs::read_dir(dir.join(name))
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        files.sort();
        let mut expected: Vec<_> = cases
            .iter()
            .map(|c| alloc::format!("{}.pvco", c.name))
            .collect();
        expected.sort();
        assert_eq!(files, expected, "files in tests/golden/{name}");
        for case in cases {
            let row = alloc::format!("| `{}` | {} |", case.name, case.about);
            assert!(readme.contains(&row), "README row missing: {row}");
        }
    }
}

/// With `Choice::Canonical` everywhere, the reference writer writes what the encoder writes
/// without adaptive bitmaps, so the two agree on the layout of every node and flat code.
#[test]
#[cfg_attr(miri, ignore = "runs the reference writer, which Miri need not check")]
fn reference_writer_matches_the_encoder() -> Result<()> {
    let inputs: [(&[u8], Vec<u8>, usize); 4] = [
        (v1::MIXED_TREE, v1::mixed_input(), v1::MIXED_BLOCK),
        (v1::MARKERS_TREE, v1::markers_input(), v1::MARKERS_BLOCK),
        (&[0x01, 0x17], v1::depth11_input(), 2048),
        (&[0x15], v1::flat_v_input(), v1::FLAT_V_BLOCK),
    ];
    let mut encoder = ByteEncoder::new();
    for (tree_bytes, input, block_size) in inputs {
        let (tree_bytes, input) = fit(tree_bytes, input);
        let tree = PivcoTree::from_bytes(&tree_bytes)?;
        let node = Node::parse(&tree_bytes);
        for (b, values) in input.chunks(block_size).enumerate() {
            let (mut headers, mut body) = (Vec::new(), Vec::new());
            encoder.encode_block(&tree, values, false, &mut headers, &mut body)?;
            let reference = Block::coded(&node, values, b, &|_| Choice::Canonical);
            assert_eq!(reference.headers, headers, "headers of block {b}");
            assert_eq!(reference.body, body, "body of block {b}");
        }
    }
    Ok(())
}

/// Turns a shorthand tree into one that codes `input`: `[0x01, 0x17]` is a vertical depth-7
/// node beside a leaf, and `[0x15]` a vertical depth-5 root, over the input's own symbols.
fn fit(tree: &[u8], input: Vec<u8>) -> (Vec<u8>, Vec<u8>) {
    let mut symbols: Vec<u8> = input
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    match *tree {
        [0x01, op] => {
            let depth = op & 0x0F;
            let flat = &symbols[..1 << depth];
            let leaf = symbols[1 << depth];
            let mut bytes = vec![0x01, op];
            bytes.extend_from_slice(flat);
            bytes.extend_from_slice(&[0x00, leaf]);
            let keep: BTreeSet<u8> = flat.iter().copied().chain([leaf]).collect();
            (
                bytes,
                input.into_iter().filter(|b| keep.contains(b)).collect(),
            )
        }
        [op] => {
            symbols.truncate(1 << (op & 0x0F));
            let mut bytes = vec![op];
            bytes.extend_from_slice(&symbols);
            let keep: BTreeSet<u8> = symbols.into_iter().collect();
            (
                bytes,
                input.into_iter().filter(|b| keep.contains(b)).collect(),
            )
        }
        _ => (tree.to_vec(), input),
    }
}

/// A frozen version's files still have the checksums it recorded, so neither a forced bless
/// nor a hand edit can change them unnoticed.
#[cfg(not(pivco_bless))]
#[test]
fn frozen_golden_files_are_unchanged() {
    for v in &VERSIONS {
        let Some(frozen) = v.frozen else { continue };
        let mut names: Vec<_> = frozen.iter().map(|&(name, _)| name).collect();
        let mut expected: Vec<_> = v.cases.iter().map(|c| c.name).collect();
        names.sort_unstable();
        expected.sort_unstable();
        assert_eq!(names, expected, "checksums of {}", v.dir);
        for case in v.cases {
            let recorded = frozen
                .iter()
                .find(|&&(name, _)| name == case.name)
                .map(|f| f.1);
            assert_eq!(
                Some(checksum(case.bytes)),
                recorded,
                "{} changed",
                case.name
            );
        }
    }
}

/// Writes the golden files that do not exist yet, and prints each version's checksums for
/// freezing it. Run it with
/// `RUSTFLAGS="--cfg pivco_bless" cargo test --lib --features std bless -- --ignored --nocapture`.
///
/// While a version is unstable, `PIVCO_BLESS=force` rewrites every one of its files. A frozen
/// version's files are never written.
#[cfg(all(pivco_bless, feature = "std"))]
#[test]
#[ignore = "writes tests/golden; run with --cfg pivco_bless"]
fn bless() -> Result<()> {
    use std::io::Write;

    let force = std::env::var("PIVCO_BLESS").is_ok_and(|v| v == "force");
    for v in &VERSIONS {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/golden")
            .join(v.dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::println!("checksums of {}:", v.dir);
        for case in v.cases {
            let path = dir.join(alloc::format!("{}.pvco", case.name));
            if v.frozen.is_some() {
                assert!(
                    path.exists(),
                    "{} is frozen; add the case to a new version",
                    v.dir
                );
                std::println!("    (\"{}\", {:#018x}),", case.name, checksum(case.bytes));
                continue;
            }
            let input = (case.input)();
            let bytes = (case.build)(&input)?;
            assert_eq!(
                decompress_bytes(&bytes)?,
                input,
                "{} does not round-trip",
                case.name
            );
            let file = if force {
                std::fs::File::create(&path)
            } else {
                std::fs::File::create_new(&path)
            };
            match file {
                Ok(mut file) => {
                    file.write_all(&bytes).unwrap();
                    std::println!("wrote {} ({} bytes)", path.display(), bytes.len());
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => panic!("{}: {e}", path.display()),
            }
            let written = std::fs::read(&path).unwrap();
            std::println!("    (\"{}\", {:#018x}),", case.name, checksum(&written));
        }
    }
    Ok(())
}
