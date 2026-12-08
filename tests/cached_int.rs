// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#![cfg(test)]

use std::mem::MaybeUninit;

use pivco::{
    BlockReader, DecodeWorkspace, JointEffort, PivcoOptions, ShallowDepth, Validity,
    encode_primitive_slice_with_cached_tree,
};

#[test]
fn cached_integer_nullable_drift_and_invalid_signed_values() {
    let len: usize = 2_113;
    let offset = 5;
    let mut mask = vec![0u8; (len + offset).div_ceil(8)];
    for i in 0..len {
        if i % 5 != 0 {
            mask[(offset + i) / 8] |= 1 << ((offset + i) % 8);
        }
    }
    let validity = Validity::Bitmask {
        bytes: &mask,
        bit_offset: offset,
    };
    let opts = PivcoOptions::pha()
        .with_block_shift(10)
        .with_joint_effort(JointEffort::Shallow(ShallowDepth::D1));
    let mut cache = None;
    for (phase, wide) in [false, false, true, true].into_iter().enumerate() {
        let values: Vec<i64> = (0..len)
            .map(|i| {
                if i % 5 == 0 {
                    i64::MIN // Nulls must not participate in sign validation.
                } else if wide && i % 11 == 0 {
                    (1i64 << 60) + i as i64
                } else {
                    (i % 7) as i64
                }
            })
            .collect();
        let (encoded, reused) =
            encode_primitive_slice_with_cached_tree(&values, true, validity, &mut cache, opts)
                .expect("cached encode");
        // Both repeated chunks must reuse; both first encounters must fit/expand.
        assert_eq!(reused, phase % 2 == 1);
        let headers: Vec<u8> = encoded
            .block_headers
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let raw: Vec<u8> = encoded
            .raw_bits
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let reader = BlockReader {
            tree: &encoded.tree,
            headers_bytes: &headers,
            tree_payload: &encoded.tree_payload,
            raw_bits: &raw,
            tree_base_offset: 0,
            raw_base_word_offset: 0,
            block_shift: encoded.block_shift,
            offset: 0,
            len,
            last_block_len: encoded.last_block_len,
        };
        let mut ws = DecodeWorkspace::for_tree(&encoded.tree, reader.block_values());
        let mut out = vec![MaybeUninit::<u64>::uninit(); len];
        let mut start = 0;
        for b in 0..reader.num_blocks() {
            let n = reader.block_len(b);
            reader
                .decode_range_into(b, 0, n, &mut ws, &mut out[start..start + n], |v| v)
                .expect("decode cached output");
            start += n;
        }
        for i in 0..len {
            if i % 5 != 0 {
                // SAFETY: Every output position was initialized by full block decode.
                assert_eq!(unsafe { out[i].assume_init() }, values[i] as u64);
            }
        }
        let mut bad = values;
        bad[1] = -1;
        assert!(
            encode_primitive_slice_with_cached_tree(&bad, true, validity, &mut cache, opts)
                .is_err()
        );
    }
    assert!(
        encode_primitive_slice_with_cached_tree(
            &[0u64; 8],
            false,
            Validity::Bitmask {
                bytes: &[],
                bit_offset: 0
            },
            &mut cache,
            opts,
        )
        .is_err()
    );
    assert!(
        encode_primitive_slice_with_cached_tree(
            &[0u64; 8],
            false,
            Validity::Bitmask {
                bytes: &[0xff],
                bit_offset: usize::MAX
            },
            &mut cache,
            opts,
        )
        .is_err()
    );
}
