// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Hand-encode every entropy table, including ones not selected by the encoder.
pub fn every_table(mut check: impl FnMut(pivco::BytesView<'_>, &[u8], usize, bool)) {
    let tables = pivco::gpu::rans_tables();
    let tree = pivco::PivcoTree::from_bytes(&[1, 0, 11, 0, 239]).unwrap();
    for table in 0..16 {
        let mut freqs = [0u32; 256];
        let mut cumulative = [0u32; 256];
        for (slot, &entry) in tables[table * 2048..(table + 1) * 2048].iter().enumerate() {
            let sym = (entry & 255) as usize;
            if freqs[sym] == 0 {
                cumulative[sym] = slot as u32;
            }
            freqs[sym] += 1;
        }
        for flip in [false, true] {
            for n in [1usize, 255, 257, 2049, 32767] {
                let mut bitmap: Vec<u8> =
                    (0..n.div_ceil(8)).map(|i| (i * 37 + i / 7) as u8).collect();
                bitmap.resize(bitmap.len().next_multiple_of(32), 0);
                let mut states = [1u32 << 15; 32];
                let mut words = Vec::new();
                for i in (0..bitmap.len()).rev() {
                    let sym = usize::from(bitmap[i] ^ if flip { 255 } else { 0 });
                    let state = &mut states[i % 32];
                    let freq = freqs[sym];
                    if *state >= freq << 20 {
                        words.push(*state as u16);
                        *state >>= 16;
                    }
                    *state = (*state / freq) * 2048 + cumulative[sym] + *state % freq;
                }
                let coded_len = 128 + 2 * words.len();
                // A nonzero offset into a larger host payload also exercises the view API.
                let mut payload = vec![0xa5; 12];
                let mut headers = vec![0x80 | (u8::from(flip) << 6) | table as u8];
                headers.extend_from_slice(&(coded_len as u16).to_le_bytes());
                for state in states {
                    payload.extend_from_slice(&state.to_le_bytes());
                }
                for word in words.into_iter().rev() {
                    payload.extend_from_slice(&word.to_le_bytes());
                }
                payload.resize(payload.len().next_multiple_of(4), 0);
                let offsets: Vec<u8> = [0u32, 12, headers.len() as u32, payload.len() as u32]
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                payload.extend_from_slice(&[0xa5; 16]);
                let view = pivco::BytesView::try_new(
                    n,
                    32768,
                    std::slice::from_ref(&tree),
                    &[],
                    &offsets,
                    &headers,
                    &payload,
                )
                .unwrap();
                let expected: Vec<u8> = (0..n)
                    .map(|i| {
                        if bitmap[i / 8] >> (i % 8) & 1 != 0 {
                            239
                        } else {
                            11
                        }
                    })
                    .collect();
                assert_eq!(view.decode().unwrap(), expected);
                check(view, &expected, table, flip);
            }
        }
    }
}

pub fn truncated_refills(
    check: impl Fn(pivco::BytesView<'_>) -> pivco::Result<()>,
) -> pivco::Result<()> {
    // All states are legal, but the declared stream ends after the initial
    // states or in the first shuffle window. Neither can supply enough
    // words for a full block. The general and binary paths share this reader.
    let tree = pivco::PivcoTree::from_bytes(&[1, 0, 11, 0, 239])?;
    for len in [128u16, 130, 254, 256, 258] {
        let [lo, hi] = len.to_le_bytes();
        let headers = [0x80, lo, hi];
        let mut body = (0..32)
            .flat_map(|_| (1u32 << 15).to_le_bytes())
            .collect::<Vec<_>>();
        body.resize(usize::from(len).next_multiple_of(4), 0);
        let offsets: Vec<_> = [0u32, 0, 3, body.len() as u32]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let view = pivco::BytesView::try_new(
            32768,
            32768,
            std::slice::from_ref(&tree),
            &[],
            &offsets,
            &headers,
            &body,
        )?;
        check(view)?;
    }
    Ok(())
}
