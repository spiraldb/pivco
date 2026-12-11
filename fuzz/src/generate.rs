// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Generators that turn fuzzer bytes into valid PIVCO inputs.
//!
//! Every generator reaches every valid value given the right bytes, and degrades to the smallest
//! valid value when the bytes run out, as `arbitrary` does. Bulk data (long value streams, raw
//! bits) comes from a seeded [`SplitMix64`], so that a few input bytes can describe a large block
//! while the structure (tree shape, markers, lengths) stays under direct fuzzer control.

use arbitrary::Result;
use arbitrary::Unstructured;

use crate::spec::MAX_DEPTH;
use crate::spec::Marker;
use crate::spec::MarkerChooser;
use crate::spec::Node;

/// Small, fast, seedable PRNG for bulk data.
#[derive(Clone)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `0..n` (`n > 0`), with negligible bias.
    pub fn below(&mut self, n: u64) -> u64 {
        ((u128::from(self.next_u64()) * u128::from(n)) >> 64) as u64
    }
}

/// Picks one of `sizes` most of the time, otherwise any value in `range`. Exhausted input gives
/// `sizes[0]`.
pub fn pick_size(
    u: &mut Unstructured<'_>,
    sizes: &[usize],
    range: core::ops::RangeInclusive<usize>,
) -> Result<usize> {
    let i = u.choose_index(sizes.len() + 1)?;
    if i < sizes.len() {
        Ok(sizes[i])
    } else {
        u.int_in_range(range)
    }
}

/// A valid tree over `alphabet` symbols (`256` for bytes, `150` for Pow2-Bin).
///
/// The leaf count comes first, then the shape: at each node the fuzzer picks a flat subtree when
/// the count is a power of two that fits, or an internal node and how many leaves go left, within
/// what the remaining depth can hold. Complete subtrees may come out as internal nodes, which
/// `pivco` never writes but must read. With `sorted`, symbols are in rank order, so the tree is
/// order-preserving.
pub fn tree(u: &mut Unstructured<'_>, alphabet: usize) -> Result<Node> {
    let k = match u.int_in_range(0..=5u8)? {
        0 => 1,
        1 => u.int_in_range(2..=4)?,
        2 => u.int_in_range(5..=16)?,
        3 => u.int_in_range(17..=64)?,
        4 => *u.choose(&[2, 4, 8, 16, 32, 64, 128, 256].map(|k: usize| k.min(alphabet)))?,
        _ => u.int_in_range(65..=alphabet)?,
    };
    let sorted = u.arbitrary::<bool>()?;
    let mut pool: Vec<u8> = (0..alphabet).map(|s| s as u8).collect();
    for i in 0..k {
        let j = u.int_in_range(i..=alphabet - 1)?;
        pool.swap(i, j);
    }
    let mut syms = pool[..k].to_vec();
    if sorted {
        syms.sort_unstable();
    }
    let mut next = syms.into_iter();
    shape(u, 0, k, &mut next)
}

fn shape(
    u: &mut Unstructured<'_>,
    depth: u32,
    k: usize,
    syms: &mut impl Iterator<Item = u8>,
) -> Result<Node> {
    if k == 1 {
        return Ok(Node::Leaf(syms.next().expect("one symbol per leaf")));
    }
    let d = k.trailing_zeros();
    let can_flat = k.is_power_of_two() && (2..=8).contains(&d) && depth + d <= MAX_DEPTH;
    if can_flat && !u.arbitrary::<bool>()? {
        return Ok(Node::Flat {
            depth: d as u8,
            syms: syms.take(k).collect(),
        });
    }
    // Each child of a node at `depth` holds at most `2^(MAX_DEPTH - depth - 1)` leaves.
    let cap = 1usize << (MAX_DEPTH - depth - 1);
    let lo = k.saturating_sub(cap).max(1);
    let hi = (k - 1).min(cap);
    let left = u.int_in_range(lo..=hi)?;
    let l = shape(u, depth + 1, left, syms)?;
    let r = shape(u, depth + 1, k - left, syms)?;
    Ok(Node::Internal(Box::new(l), Box::new(r)))
}

/// How a stream draws its values from a tree's leaves.
#[derive(Clone, Debug)]
pub enum Dist {
    /// Each value indexes the leaves with one fuzzer byte; the bytes repeat when they run out.
    Direct(Vec<u8>),
    /// One hot leaf with probability `hot / 65536`, otherwise a uniform leaf.
    Skewed { hot: usize, p: u32, seed: u64 },
    /// Runs of one leaf, with lengths up to `max_run`.
    Runs { max_run: u64, seed: u64 },
    /// Uniform over the first `count` leaves, leaving the rest of the tree empty.
    Subset { count: usize, seed: u64 },
}

impl Dist {
    pub fn arbitrary(u: &mut Unstructured<'_>, leaves: usize) -> Result<Self> {
        Ok(match u.int_in_range(0..=3u8)? {
            0 => Self::Direct(u.bytes(u.len().min(64))?.to_vec()),
            1 => Self::Skewed {
                hot: u.int_in_range(0..=leaves - 1)?,
                // Probabilities around the sparse (1/64) and rANS (1/64..1/3) gates, and the
                // constant ends.
                p: *u.choose(&[65_536, 65_535, 65_024, 64_512, 60_000, 49_152, 32_768, 0])?,
                seed: u.arbitrary()?,
            },
            2 => Self::Runs {
                max_run: *u.choose(&[1, 8, 100, 5_000, 40_000])?,
                seed: u.arbitrary()?,
            },
            _ => Self::Subset {
                count: u.int_in_range(1..=leaves)?,
                seed: u.arbitrary()?,
            },
        })
    }

    /// `len` leaf indices.
    #[must_use]
    pub fn sample(&self, leaves: usize, len: usize, salt: u64) -> Vec<usize> {
        match self {
            Self::Direct(bytes) => {
                if bytes.is_empty() {
                    return vec![0; len];
                }
                (0..len)
                    .map(|i| usize::from(bytes[i % bytes.len()]) % leaves)
                    .collect()
            }
            Self::Skewed { hot, p, seed } => {
                let mut rng = SplitMix64::new(seed ^ salt);
                (0..len)
                    .map(|_| {
                        if rng.below(65_536) < u64::from(*p) {
                            *hot % leaves
                        } else {
                            rng.below(leaves as u64) as usize
                        }
                    })
                    .collect()
            }
            Self::Runs { max_run, seed } => {
                let mut rng = SplitMix64::new(seed ^ salt);
                let mut out = Vec::with_capacity(len);
                while out.len() < len {
                    let leaf = rng.below(leaves as u64) as usize;
                    let run = 1 + rng.below(*max_run) as usize;
                    out.extend(core::iter::repeat_n(leaf, run.min(len - out.len())));
                }
                out
            }
            Self::Subset { count, seed } => {
                let mut rng = SplitMix64::new(seed ^ salt);
                (0..len)
                    .map(|_| rng.below((*count).min(leaves) as u64) as usize)
                    .collect()
            }
        }
    }
}

/// Picks markers from fuzzer bytes, one per bitmap, falling back to a seeded PRNG for long
/// streams. A "policy" byte biases it towards the structurally interesting markers, because a
/// uniform pick among the 37 markers would almost always be rANS.
pub struct FuzzMarkers {
    bytes: Vec<u8>,
    pos: usize,
    rng: SplitMix64,
    policy: u8,
}

impl FuzzMarkers {
    pub fn arbitrary(u: &mut Unstructured<'_>) -> Result<Self> {
        Ok(Self {
            policy: u.int_in_range(0..=3)?,
            rng: SplitMix64::new(u.arbitrary()?),
            bytes: u.bytes(u.len().min(32))?.to_vec(),
            pos: 0,
        })
    }

    fn next_byte(&mut self) -> u8 {
        let b = self
            .bytes
            .get(self.pos)
            .copied()
            .unwrap_or_else(|| self.rng.next_u64() as u8);
        self.pos += 1;
        b
    }
}

impl MarkerChooser for FuzzMarkers {
    fn choose(&mut self, _n: usize, _ones: usize, eligible: &[Marker]) -> usize {
        let b = self.next_byte();
        let special = eligible
            .iter()
            .position(|m| !matches!(m, Marker::Raw | Marker::Rans { .. }));
        match self.policy {
            // Raw and the constant markers only.
            0 => special
                .filter(|&i| matches!(eligible[i], Marker::AllZero | Marker::AllOne))
                .unwrap_or(0),
            // Prefer constant and sparse markers when they apply, else Raw or rANS evenly.
            1 => match special {
                Some(i) if b & 1 == 0 => i + usize::from(b >> 1) % (eligible.len() - i - 32).max(1),
                _ if b & 2 == 0 => 0,
                _ => eligible.len() - 32 + usize::from(b >> 3) % 32,
            },
            // Any eligible marker, uniformly.
            2 => usize::from(b) % eligible.len(),
            // rANS only, any table.
            _ => eligible.len() - 32 + usize::from(b) % 32,
        }
    }

    /// About one block in eight raw, except under the plain policy.
    fn raw_block(&mut self) -> bool {
        self.policy != 0 && self.next_byte() & 7 == 0
    }
}

/// A kernel cap for this input. One byte, so the fuzzer can steer it.
pub fn kernel_cap(u: &mut Unstructured<'_>) -> Result<pivco::__fuzz::KernelCap> {
    use pivco::__fuzz::KernelCap;
    Ok(*u.choose(&[KernelCap::Native, KernelCap::NoAvx512, KernelCap::Scalar])?)
}
