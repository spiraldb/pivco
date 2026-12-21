# SIMD dispatch

`src/simd` holds one portable implementation of each op plus kernels for NEON, AVX2 and
AVX-512. This page says how to tell which code a function runs, and records a planned follow-up.

## Which functions run SIMD

- **Ops that can run SIMD take `lvl: Level`.** Each one `match`es on it with no wildcard arm, and
  each arm names the function that level runs. The `match` is the documentation: read it to see
  which kernel each level gets and which size gates send short inputs to the scalar path.
- **Kernels are named after their instruction set.** `<op>_neon` lives in `src/simd/neon`,
  `<op>_avx2` and `<op>_popcnt` live in `src/simd/x86`, and `<op>_avx512` lives in
  `src/simd/x86_512`. Each is a `#[target_feature]` function, called only from its op's `match`.
- **The portable version is `<op>_scalar`.** It is the `Level::Scalar` arm and the fallback for
  inputs below a kernel's size gate.
- **A function without `lvl` runs no SIMD of its own,** except for ops still being moved onto
  `Level`, which check CPU features themselves on every call.

## How the level reaches an op

`level()` detects the CPU once and caches the result (`cpufeatures` on x86_64, which works without
`std`). NEON is known at compile time. Each public function reads `level()` once and passes it
down. Recursive walkers keep it in their state, as `DirectDec` does. A `Level` variant exists
only on targets that can run it, and each arm carries the same `cfg`, so a missing arm fails to
compile on that target.

The `unsafe` arms trust the value, so get a `Level` only from `level()`.

## Follow-up: inline kernels into their callers

A `#[target_feature]` kernel can inline only into a function compiled with the same features. With
the runtime `Level`, the codec is compiled once for the baseline CPU, so every kernel call is
a real call: one predictable branch plus the call overhead.

The planned follow-up replaces `lvl: Level` with a zero-sized token type per level:

```rust
pub(crate) trait Simd: Copy {
    const LEVEL: Level;
    // One method per recursion point, which re-enters through that level's entry function.
    fn decode_node(self, dec: &mut DirectDec<'_, Self>, ..) -> bool;
}

#[inline(always)]
pub(crate) fn popcount_bits<S: Simd>(_: S, bm: &[u8], bit_len: usize) -> usize {
    match S::LEVEL { /* the same exhaustive arms, folded at compile time */ }
}
```

- Each public function dispatches once into a `#[target_feature]` entry function for its level.
- The generic code below it is `#[inline(always)]`, so the kernels inline with their features.
- Recursion goes back through a `#[target_feature]` function on the token (co-recursion), because
  a function that calls itself cannot inline into the entry function.
- Ops keep their exhaustive `match`, now on a constant.

What to watch:

- **Break points need entry functions.** Each recursion point or `#[inline(never)]` function on a
  hot path needs one entry function per level: `decode_node`, `eval_spine_node`, `skip_subtree`,
  `decode_leaf_pair_root`, `encode_block_symbols_spine` and `materialize_coded`. A generic
  function on a hot path that is neither `#[inline(always)]` nor reached through an entry function
  silently falls back to out-of-line kernel calls.
- **Public functions can share one entry function per level.** It can be generic over the work to
  run. In a prototype, passing the arguments through a struct cost the whole gain on the hot
  recursion, so keep those entry functions hand-written.
- **The codec is compiled once per level,** four copies on x86_64.
- **Measure before adopting it.** In a microbenchmark that walked a 32 KiB block, inlining saved
  about 20% when each kernel call covered 64 bytes, about 5% at 256 bytes, and nothing measurable
  at 2 KiB. Measure node sizes on the CodSpeed corpora, then compare the decode path alone against
  the runtime `Level` before converting the rest.
