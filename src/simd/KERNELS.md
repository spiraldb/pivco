# SIMD kernels by op

For each op in `src/simd/mod.rs` (the only place a backend is chosen), this table lists the
intrinsic kernel each ISA runs and what runs when no arm applies. Arms are tried in the order
NEON, AVX-512, AVX2, default.

Cells give the kernel, then its gate in brackets: the size check and any CPU features beyond the
column's own. Other notation:

- **→ AVX2**: AVX-512 machines take the AVX2 arm.
- **—**: no kernel; that ISA uses the default.
- **caller**: the op returns `false`/`None`, and the scalar fallback lives at the call site named.
- Kernel paths are relative to `src/simd/`: `neon::` is `neon/`, `x86::` is `x86/` (AVX2),
  `x86_512::` is `x86_512/`.

Keep this table in step with `mod.rs`: a change to a ladder updates its row in the same PR.

Ops converted to `level::Level` (`popcount_bits`, `all_bytes_eq`, `pack_eq_bytes`) read the level
once and `match` on it with no wildcard arm. Their `match` is the authoritative version of their
row. Levels: `Scalar`, `Neon` (compile time), `Avx2` (AVX2 + POPCNT), `Avx512` (the `x86_512`
set) and `Avx512Ice` (`Avx512` plus VPOPCNTDQ, GFNI and BITALG). Detection uses `cpufeatures`,
which works without `std`.

## bits

| Op | NEON | AVX-512 | AVX2 | Default |
|---|---|---|---|---|
| `popcount_bits` | `popcount_bits_neon` [128 ≤ bits ≤ 524,280] | `Avx512Ice`: `popcount_bits_avx512`; `Avx512`: the AVX2 arm | `popcount_bits_avx2` [bits ≥ 512], else `popcount_bits_popcnt` | `popcount_bits_scalar` |
| `rank_before` | — | — | — | inline word popcount |
| `all_bytes_eq` | `all_bytes_eq_neon` [len ≥ 16] | `all_bytes_eq_avx512` [len ≥ 64], else `all_bytes_eq_avx2` [len ≥ 32] | `all_bytes_eq_avx2` [len ≥ 32] | `all_bytes_eq_scalar` |
| `pack_eq_bytes` | `pack_eq_bytes_neon` [len ≥ 8] | `pack_eq_bytes_avx512` [any len] | `pack_eq_bytes_avx2` [len ≥ 32] | `pack_eq_bytes_scalar` |
| `pack_64_bytes01` | `pack_64_bytes01_neon` [always; no scalar compiled] | → AVX2 | `pack_64_bytes01_avx2` | `pack_64_bytes01_scalar` (SWAR) |
| `pack_bytes01_words` | — (per chunk `pack_64_bytes01` → NEON) | → AVX2 | `pack_bytes01_words_avx2` | per-chunk `pack_64_bytes01` |
| `count_pop01238_bytes` | `count_pop01238_bytes_neon` [len ≥ 16] | `count_pop01238_bytes_avx512` [GFNI + BITALG], else → AVX2 | `count_pop01238_bytes_avx2` [len ≥ 32] | `count_pop01238_bytes_scalar` |

## lut

| Op | NEON | AVX-512 | AVX2 | Default |
|---|---|---|---|---|
| `map_bytes_lut_unchecked` / `map_bytes_lut` | `map_bytes_lut_neon::<CHECK_FF>` [len ≥ 16] | `map_bytes_lut_avx512::<CHECK_FF>` [any len] | `map_bytes_lut_avx2::<CHECK_FF>` [len ≥ 64] | `map_bytes_lut_scalar_raw` |
| `map_bytes_lut_bounded` / `_checked` | `map_bytes_lut_bounded_neon` [len ≥ 16, max_sym < 192], else unbounded row | `map_bytes_lut_bounded_avx512` [any len] | `map_bytes_lut_bounded_avx2` [len ≥ 32] | the unbounded row above |
| `find_first_unseen` (also `patch_unseen_counts`, `all_bytes_covered`) | `find_first_unseen_neon` [len ≥ 64] | → AVX2 | `find_first_unseen_avx2` [len ≥ 64] | inline loop |
| `accumulate_histogram_simd` | `neon::accumulate_boolean` [len ≥ 1024, `bytes[0] ≤ 1`] | `histogram_tail_avx512` [len ≥ 16 KiB, GFNI + BITALG, no bin can overflow], tried after the AVX2 boolean arm | `x86::accumulate_boolean` [len ≥ 1024, `bytes[0] ≤ 1`] | caller: `tree.rs:51` scalar histogram |

## merge

| Op | NEON | AVX-512 | AVX2 | Default |
|---|---|---|---|---|
| `merge_vec_vec` (+ `_in_place_left/right`) | `merge_vec_vec_neon` [both sources ≥ 16] | `merge_vec_vec_avx512` [any] | `merge_vec_vec_avx2` [both sources ≥ 16, popcnt] | `merge_vec_vec_tail_raw` |
| `merge_cst_vec`, `merge_vec_cst` (+ `_in_place`), via `merge_cst_side_raw::<INVERT>` | `merge_cst_side_neon` [source ≥ 16; sparse mode when count·8 < k] | `merge_cst_side_avx512` [any] | `merge_cst_side_sparse_avx2` [count·64 < k and k ≥ 256], else `merge_cst_side_avx2` [source ≥ 16 or k ≥ 64, popcnt] | `merge_cst_side_tail_raw` |
| `merge_cst_cst` | `merge_cst_cst_neon` [always; no scalar compiled] | `merge_cst_cst_avx512` | `merge_cst_cst_avx2` [no popcnt needed] | `merge_cst_cst_scalar` |
| `merge_flat4` (`x86_512/fused.rs`) | — | inherent kernel, called from `codec/plan.rs`, not via `mod.rs` | — | caller: separate merge and unpack |

## flat

| Op | NEON | AVX-512 | AVX2 | Default |
|---|---|---|---|---|
| `unpack_flat_codes` d2 | `unpack_flat_d2_neon` [n ≥ 16] | `unpack_flat_avx512::<2>` [any n] | `unpack_flat_d2_avx2` [n ≥ 16] | `unpack_flat_codes_scalar` |
| d3 | `unpack_flat_d3_neon` [n ≥ 8] | `unpack_flat_avx512::<3>` | `unpack_flat_d3_avx2` [n ≥ 32] | `unpack_flat_codes_scalar` |
| d4 | `unpack_flat_d4_neon` [n ≥ 16] | `unpack_flat_d4_avx512` | `unpack_flat_d4_avx2` [n ≥ 16] | `unpack_flat_codes_scalar` |
| d5 | `unpack_flat_d5_neon` [n ≥ 8] | `unpack_flat_avx512::<5>` | `unpack_flat_d5_avx2` [n ≥ 16] | `unpack_flat_codes_scalar` |
| d6 | `unpack_flat_d6_neon` [n ≥ 8] | `unpack_flat_avx512::<6>` | `unpack_flat_d6_avx2` [n ≥ 16] | `unpack_flat_codes_scalar` |
| d7 (`unpack_flat_wide`) | `unpack_flat_d7_neon` [n ≥ 16] | `unpack_flat_avx512::<7>` [n ≥ 16] | `unpack_flat_d7_avx2` [n ≥ 16, all packed bytes present] | `unpack_flat_wide_scalar` |
| d8 | identity table → copy; otherwise the `map_bytes_lut` row | same | same | same |
| `try_unpack_vertical` d2–d7 | `neon::unpack_vertical::<D>` | `x86_512::unpack_vertical::<D>` | `x86::unpack_vertical::<D, K>` | caller: `vertical.rs` tile loop + `map_bytes_lut_bounded` |
| `pack_flat_codes` | `pack_flat_codes_neon` [len ≥ 16] | `pack_flat_codes_avx512` [len ≥ 64] | `pack_flat_codes_avx2` [len ≥ 32, d ≤ 7, AVX-512 arm did nothing] | `pack_flat_tail_raw` finishes every path; d8 with base 0 is a copy |
| `try_encode_flat_root` | `encode_flat_root_neon::<CHECK_FF>` [≥ 32 symbols] | — | — | `None` (caller: map + `pack_flat_codes`) |

## partition

| Op | NEON | AVX-512 | AVX2 | Default |
|---|---|---|---|---|
| `partition_ranks_for_children` both sides | `partition_ranks_neon` [len ≥ 16, slack 8] | `partition_ranks_sides_avx512::<KL,KR>` [len ≥ 64, slack 64 on kept sides] | `partition_ranks_sides_avx2::<KL,KR>` [len ≥ 16, slack 8, popcnt] | `partition_ranks_sides_scalar::<KL,KR>` |
| one side | `partition_one_side_neon::<KR>` [slack 64] | as above | as above | as above |
| bitmap only | `build_bitmap_ge_neon` [len ≤ 524,280] | as above | as above | as above |
| `partition_mapped_root` | — | `mapped_partition::<B, KL, KR>`, B ∈ {1, 2, 4} by `max_sym` | `partition_mapped_avx2::<ROWS, KL, KR>`, ROWS ∈ {1, 2, 4, 8, 16} | none: callers check `mapped_partition_available()` |
| `encode_spine_bits` | — | `x86_512_encode_spine::encode_spine_bits_fast` | `x86_encode_spine::encode_spine_bits_fast` [popcnt, fast PEXT] | none: asserts; callers check `encode_spine_available()` |

## rans

| Op | NEON | AVX-512 | AVX2 | Default |
|---|---|---|---|---|
| `encode_byte_rans_simd` | `encode_byte_rans_neon` [little-endian] | `encode_byte_rans_avx512` | `encode_byte_rans_avx2` [popcnt] | caller: `bitmap_rans.rs` scalar coder |
| `decode_byte_rans` | `decode_byte_rans_neon` (the arm lacks the little-endian `cfg` its kernel needs) | `decode_byte_rans_avx512` | `decode_byte_rans_avx2` [popcnt] | caller: `bitmap_rans.rs` scalar decoder |
| `reverse_copy_u16_le` | `reverse_copy_u16_le_neon` [little-endian] | `reverse_copy_u16_le_avx512` [len ≥ 32] | `reverse_copy_u16_le_avx2` [len ≥ 16] | inline loop |

## dp

| Op | NEON | AVX-512 | AVX2 | Default |
|---|---|---|---|---|
| `dp_sweep_row_simd` | `dp_sweep_row_neon` [jcap < 36, stride ≥ 36; **uses FMA**], else `dp_sweep_row_neon_general` | `x86_dp::sweep_avx512` [jcap < 128, bmax ≤ 8], else `dp_sweep_row_avx512` | `x86_dp::sweep_avx2` [jcap < 32, bmax ≤ 8], else `dp_sweep_row_avx2` | caller: `joint.rs` scalar sweep |
| packed sweep (`PackedDpSweep`) | — | — (not used when AVX-512 is present) | `x86_dp::sweep_packed_avx2` [`packed_dp_available()`] | caller: unpacked sweep |
| `dp_double_row_simd` (rectangular) | `dp_double_row_neon` (no intrinsics) | `dp_double_row_avx512::<false>` [cost.len < i32::MAX] | `dp_double_row_avx2` [cost.len < i32::MAX] | caller: `joint.rs` |
| `dp_double_row_triangular_simd` | — (aarch64 uses the rectangular layout) | `dp_double_row_avx512::<true>` | `dp_double_row_triangular_avx2` (no intrinsics) | caller: `joint.rs` |
| `dp_trace_packed`, `shallow_cost_row` | — | — | — | scalar only |

## Backend choices made outside `mod.rs`

| Where | Decision |
|---|---|
| `codec/plan.rs:117` | The tight (unpadded) merge plan is used only when the CPU lacks AVX-512, which masks its loads. |
| `codec/plan.rs:387-409` | The fused root merge plus d4 unpack, `x86_512::fused::merge_flat4`, runs only with AVX-512. |

## What the table shows

- **Scalar on some targets lives at the call site, not in the op.** Nine ops do this:
  `accumulate_histogram_simd`, `try_unpack_vertical`, `try_encode_flat_root`,
  `encode_byte_rans_simd`, `decode_byte_rans`, and the four DP ops.
- **AVX-512 machines run AVX2 code** for `pack_64_bytes01`, `pack_bytes01_words` and
  `find_first_unseen`, and for `popcount_bits` and `count_pop01238_bytes` when the CPU lacks
  VPOPCNTDQ or GFNI + BITALG.
- **On NEON, `pack_64_bytes01` and `merge_cst_cst` have no scalar build at all,** and 9 NEON arms
  ignore `neon_disabled_for_tests()`: `popcount_bits`, the three merges, `unpack_flat_codes`,
  `unpack_flat_wide`, `pack_flat_codes`, `pack_64_bytes01`, `partition_ranks_for_children`.
  Tests on aarch64 cannot compare those kernels against scalar.
- **Two "kernels" contain no intrinsics:** `dp_double_row_neon` and
  `dp_double_row_triangular_avx2`.
