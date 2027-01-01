// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use super::{BLOCK_TAG, Codec};
use crate::FormatVersion::{Unstable, V1};
use crate::inspect::{Field, inspect_bytes, inspect_bytes_with_max_version};
use crate::{
    BYTE_BLOCK_SIZE, ByteDecoder, ByteOptions, BytePredicate, BytesView, Compressor, EncodedBytes,
    Error, FormatVersion, Result, Strategy, compress_bytes, decompress, decompress_bytes_into,
    decompressed_len,
};
use alloc::vec;
use alloc::vec::Vec;

// Two symbols force a single partition bitmap. Lag two predicts every bit
// after the first pair, so XOR beats a raw bitmap even on a short block.
fn alternating() -> Vec<u8> {
    [17, 203].repeat(1024)
}

#[test]
fn unstable_requires_an_explicit_reader_and_writer() -> Result<()> {
    assert_eq!(FormatVersion::default(), V1);
    assert_eq!(ByteOptions::pha().version, V1);
    assert!(V1 < Unstable);
    assert_eq!(Unstable.to_byte(), 255);
    assert_eq!(FormatVersion::from_byte(255)?, Unstable);

    let input = alternating();
    let stable = Compressor::new().compress(&input, Strategy::Balanced)?;
    assert_eq!(stable[4], V1.to_byte());
    assert_eq!(decompress(&stable)?, input);
    let wire = Compressor::new()
        .with_max_version(Unstable)
        .compress(&input, Strategy::Balanced)?;
    assert_eq!(&wire[..4], b"PVCO");
    assert_eq!(wire[4], Unstable.to_byte());
    assert!(wire.len() < stable.len());

    let mut trees = Vec::new();
    let mut out = vec![0; input.len() + 1];
    assert_eq!(
        decompress(&wire),
        Err(Error::UnsupportedVersion { version: 255 })
    );
    assert!(ByteDecoder::new().decompress(&wire).is_err());
    assert!(decompress_bytes_into(&wire, &mut out).is_err());
    assert!(decompressed_len(&wire).is_err());
    assert!(ByteDecoder::for_container(&wire).is_err());
    assert!(BytesView::parse(&wire, &mut trees).is_err());
    assert!(EncodedBytes::from_bytes(&wire).is_err());
    assert!(inspect_bytes(&wire).error.is_some());

    let mut reader = ByteDecoder::new().with_max_version(Unstable);
    assert_eq!(reader.decompress(&wire)?, input);
    assert_eq!(reader.decompress(&stable)?, input);
    out.fill(77);
    assert_eq!(reader.decompress_into(&wire, &mut out)?, input.len());
    assert_eq!(&out[..input.len()], input);
    assert_eq!(out[input.len()], 77);
    assert!(reader.with_max_version(V1).decompress(&wire).is_err());
    Ok(())
}

#[test]
fn experimental_tags_are_disjoint_from_numbered_markers() {
    assert!(crate::BitmapMarker::from_byte(BLOCK_TAG).is_err());
    for tag in super::BITMAP_TAGS {
        assert!(crate::BitmapMarker::from_byte(tag).is_err());
    }
    for codec in Codec::ALL {
        assert!(super::BITMAP_TAGS.contains(&(*codec as u8)));
    }
}

#[test]
fn writer_records_the_oldest_version_needed() -> Result<()> {
    // A reused compressor must forget a previous block's experimental win.
    let mut encoder = Compressor::new().with_max_version(Unstable);
    assert_eq!(
        encoder.compress(&alternating(), Strategy::Balanced)?[4],
        Unstable.to_byte()
    );
    for input in [&[][..], b"aba", &[17; 2048]] {
        let wire = encoder.compress(input, Strategy::Balanced)?;
        assert_eq!(wire[4], V1.to_byte());
        assert_eq!(decompress(&wire)?, input);
        assert_eq!(EncodedBytes::from_bytes(&wire)?.version(), V1);
        assert_eq!(inspect_bytes(&wire).error, None);
    }
    Ok(())
}

#[test]
fn block_versions_survive_owned_borrowed_and_independent_buffers() -> Result<()> {
    // Only the middle block has an unstable node. Its neighbours catch checks
    // that only examine block zero or scan unrelated headers after slicing.
    let mut input = vec![17; BYTE_BLOCK_SIZE];
    input.extend([17, 203].repeat(BYTE_BLOCK_SIZE / 2));
    input.extend([203; 37]);
    let owned =
        EncodedBytes::encode_with_options(&input, ByteOptions::pha().with_version(Unstable))?;
    assert_eq!(owned.version(), Unstable);
    assert_eq!(owned.decode()?, input);
    let wire = owned.to_bytes()?;
    assert_eq!(wire[4], Unstable.to_byte());
    let restored = EncodedBytes::from_bytes_with_max_version(&wire, Unstable)?;
    assert_eq!(restored.version(), Unstable);
    assert_eq!(restored.to_bytes()?, wire);
    assert_eq!(restored.decode()?, input);

    let mut trees = Vec::new();
    let parsed = BytesView::parse_with_max_version(&wire, &mut trees, Unstable)?;
    let parts = restored.into_parts();
    assert!(parts.try_view().is_err());
    for view in [
        parsed,
        owned.as_view(),
        parts.try_view_with_max_version(Unstable)?,
    ] {
        assert_eq!(view.version(), Unstable);
        assert_eq!(view.num_blocks(), 3);
        assert_eq!(view.decode()?, input);
        for (i, version) in [V1, Unstable, V1].into_iter().enumerate() {
            let slice = view.slice_blocks(i..i + 1)?;
            let start = i * BYTE_BLOCK_SIZE;
            let end = (start + BYTE_BLOCK_SIZE).min(input.len());
            assert_eq!(slice.version(), version);
            assert_eq!(slice.decode()?, input[start..end]);
            assert_eq!(slice.get(0)?, input[start]);
        }
        // A V1-only range works even on an explicitly opened mixed view.
        // Reject a range spanning an experimental block before writing.
        let mut reader = ByteDecoder::new();
        let mut out = vec![0; view.len()];
        for end in [BYTE_BLOCK_SIZE + 1, view.len()] {
            assert_eq!(
                view.decode_range_into(0, end, &mut reader, &mut out),
                Err(Error::UnsupportedVersion { version: 255 })
            );
        }
        assert!(out.iter().all(|&byte| byte == 0));
        view.decode_range_into(0, 1, &mut reader, &mut out)?;
        assert_eq!(out[0], input[0]);
        assert_eq!(
            crate::decode_symbol_at(view.block_tree(1), view.block(1), BYTE_BLOCK_SIZE, 0),
            Err(Error::UnsupportedVersion { version: 255 })
        );
        let start = BYTE_BLOCK_SIZE - 1;
        let end = 2 * BYTE_BLOCK_SIZE + 1;
        assert_eq!(view.decode_range(start, end)?, input[start..end]);
    }
    Ok(())
}

#[test]
fn unstable_points_and_predicates_include_a_partial_byte() -> Result<()> {
    let mut input = alternating();
    input.extend([17, 203, 17]);
    let owned =
        EncodedBytes::encode_with_options(&input, ByteOptions::op_pha().with_version(Unstable))?;
    assert_eq!(owned.version(), Unstable);
    for i in [0, 1, 7, 8, 127, 128, input.len() - 2, input.len() - 1] {
        assert_eq!(owned.get(i)?, input[i]);
    }
    assert!(owned.get(input.len()).is_err());
    let mut expected = vec![0xaa; input.len() / 8];
    expected.push(0b010);
    for pred in [
        BytePredicate::Eq(203),
        BytePredicate::NotEq(17),
        BytePredicate::Gt(100),
    ] {
        assert_eq!(owned.evaluate_predicate(pred)?, expected);
    }
    Ok(())
}

#[test]
fn changing_the_declared_version_cannot_enable_unstable_blocks() -> Result<()> {
    let input = alternating();
    let mut wire = compress_bytes(&input, ByteOptions::pha().with_version(Unstable))?;
    let layout = inspect_bytes_with_max_version(&wire, Unstable);
    assert_eq!(layout.error, None);
    assert!(
        layout
            .regions
            .iter()
            .any(|r| r.field == Field::Version(255))
    );
    assert_eq!(layout.blocks.len(), 1);
    let block = &layout.blocks[0];
    assert_eq!(block.symbols, input);
    let (start, end) = block.headers;
    assert!(end >= start + 2);
    assert_eq!(&wire[start..start + 2], &[BLOCK_TAG, Codec::Xor as u8]);

    // Even a reader that understands XOR must enforce the declared version.
    wire[4] = V1.to_byte();
    for max in [V1, Unstable] {
        let mut trees = Vec::new();
        assert!(
            ByteDecoder::new()
                .with_max_version(max)
                .decompress(&wire)
                .is_err()
        );
        assert!(BytesView::parse_with_max_version(&wire, &mut trees, max).is_err());
        assert!(EncodedBytes::from_bytes_with_max_version(&wire, max).is_err());
        assert!(inspect_bytes_with_max_version(&wire, max).error.is_some());
    }

    // An opt-in reader must still reject unknown versions and node markers.
    wire[4] = 254;
    let mut reader = ByteDecoder::new().with_max_version(Unstable);
    assert!(reader.decompress(&wire).is_err());
    wire[4] = Unstable.to_byte();
    wire[start + 1] = 0x4f;
    assert!(reader.decompress(&wire).is_err());
    assert!(
        inspect_bytes_with_max_version(&wire, Unstable)
            .error
            .is_some()
    );
    Ok(())
}

#[test]
fn fitted_tree_obeys_the_limit() -> Result<()> {
    let mut writer = Compressor::new().with_max_version(Unstable);
    let input = alternating();
    let (_, tree) = writer.compress_and_fit(&input, Strategy::Balanced)?;
    let mut wire = Vec::new();
    writer.compress_with_tree_into(&input, &tree, &mut wire)?;
    assert_eq!(wire[4], Unstable.to_byte());
    assert_eq!(
        ByteDecoder::new()
            .with_max_version(Unstable)
            .decompress(&wire)?,
        input
    );
    assert!(matches!(
        writer.compress_with_tree_into(&[0], &tree, &mut wire),
        Err(Error::MissingSymbol { .. })
    ));
    Ok(())
}

#[test]
fn every_candidate_can_win_miri() -> Result<()> {
    let mut reader = ByteDecoder::new().with_max_version(Unstable);
    let input: Vec<u8> = (0..if cfg!(miri) { 2048 } else { BYTE_BLOCK_SIZE })
        .map(|i| ((i / 8) & 1) as u8)
        .collect();
    let baseline = super::compress_with(&input, &[])?;
    for codec in crate::tests::sizes(Codec::ALL.iter().copied(), &[Codec::Xor]) {
        let wire = super::compress_with(&input, &[codec])?;
        let layout = inspect_bytes_with_max_version(&wire, Unstable);
        assert_eq!(layout.error, None);
        assert!(
            layout
                .regions
                .iter()
                .any(|r| r.field == Field::ExperimentalPayload { codec, flat: false })
        );
        assert!(wire.len() < baseline.len());
        assert_eq!(reader.decompress(&wire)?, input);
    }
    Ok(())
}

#[test]
fn flat_root_and_bad_records_miri() -> Result<()> {
    assert!(crate::BitmapMarker::from_byte(super::FLAT).is_err());
    let input: Vec<u8> = (0..2048).map(|i| (i % 4) as u8).collect();
    let codec = Codec::Xor;
    let mut wire = super::compress_with(&input, &[codec])?;
    assert!(wire.len() < super::compress_with(&input, &[])?.len());
    let mut reader = ByteDecoder::new().with_max_version(Unstable);
    assert_eq!(reader.decompress(&wire)?, input);
    let layout = inspect_bytes_with_max_version(&wire, Unstable);
    assert_eq!(layout.error, None);
    assert!(
        layout
            .regions
            .iter()
            .any(|r| r.field == Field::ExperimentalPayload { codec, flat: true })
    );
    let header = layout.blocks[0].headers.0 + 1;
    assert_eq!(wire[header..header + 3], [super::FLAT, 0, codec as u8]);
    for i in 0..5 {
        let old = wire[header + i];
        wire[header + i] = 255;
        assert!(reader.decompress(&wire).is_err());
        wire[header + i] = old;
    }
    Ok(())
}

#[test]
fn packed_codes_across_tree_shapes() -> Result<()> {
    let mut reader = ByteDecoder::new().with_max_version(Unstable);
    // A mix of internal and flat nodes from ClickBench PageCharset.
    let mixed = b"windows-1251;charset".repeat(12000);
    assert_eq!(
        reader.decompress(&super::compress_with(&mixed, Codec::ALL)?)?,
        mixed
    );
    for depth in 2..=8 {
        let input: Vec<u8> = (0..BYTE_BLOCK_SIZE + 539)
            .map(|i| (i % (1 << depth)) as u8)
            .collect();
        for codecs in [Codec::ALL, &[], &[Codec::Xor][..]] {
            assert_eq!(
                reader.decompress(&super::compress_with(&input, codecs)?)?,
                input
            );
        }
    }
    Ok(())
}

#[test]
fn adjacent_raw_and_compressed_flat_codes_miri() -> Result<()> {
    // A raw horizontal node has no header. Its decoder must leave the
    // following vertical node's optional record for that node to consume.
    let tree = crate::PivcoTree::from_bytes(&[1, 2, 0, 1, 2, 3, 0x12, 4, 5, 6, 7])?;
    let mut seed = 97u32;
    let input: Vec<u8> = (0..1025)
        .flat_map(|i| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            [(seed & 3) as u8, 4 + (i % 4) as u8]
        })
        .collect();
    let opts = ByteOptions::pha().with_version(Unstable);
    let owned = EncodedBytes::encode_with_tree(&input, tree, opts)?;
    let wire = owned.to_bytes()?;
    let layout = inspect_bytes_with_max_version(&wire, Unstable);
    assert_eq!(layout.error, None);
    let flats: Vec<_> = layout
        .regions
        .iter()
        .filter_map(|region| match region.field {
            Field::ExperimentalFlat(i) => Some(i),
            _ => None,
        })
        .collect();
    assert_eq!(flats, [2]);
    assert!(layout.regions.iter().any(|r| r.field == Field::FlatCodes));
    let mut workspace = crate::DecodeWorkspace::default();
    let mut out = vec![0; input.len()];
    let before = workspace.allocated_bytes();
    owned
        .as_view()
        .decode_into_with_workspace(&mut workspace, &mut out)?;
    let warmed = workspace.allocated_bytes();
    assert!(warmed > before);
    assert_eq!(out, input);
    out.fill(0);
    owned
        .as_view()
        .decode_into_with_workspace(&mut workspace, &mut out)?;
    assert_eq!(workspace.allocated_bytes(), warmed);
    assert_eq!(out, input);
    assert_eq!(owned.get(input.len() - 1)?, input[input.len() - 1]);
    assert!(ByteDecoder::new().decompress(&wire).is_err());
    Ok(())
}
