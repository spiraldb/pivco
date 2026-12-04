// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Real-data inputs for the benchmarks in `benches/real.rs`, and the C `pivco-huffman` they are
//! compared with.
//!
//! `scripts/fetch-bench-data.sh` downloads the inputs into `.bench-data/` at the repository root,
//! or into `$PIVCO_BENCH_DATA`. Without them every list here is empty and the benchmarks run
//! nothing.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::OnceLock;

/// Default cap on each byte input. It keeps one encode iteration of the slowest side under the
/// 1 ms that `BENCHMARKING.md` asks for. Set `PIVCO_BENCH_MAX_BYTES` to change it, or to `0` to
/// use whole files (up to the 8 MiB the fetch script stores).
pub const DEFAULT_MAX_BYTES: usize = 512 << 10;

/// Default cap on the rows of each integer column. Set `PIVCO_BENCH_MAX_ROWS` to change it, or
/// to `0` to use every stored row.
pub const DEFAULT_MAX_ROWS: usize = 256 << 10;

/// One benchmark input: a file name without its directory, and its contents after the cap.
pub struct Input<T> {
    pub name: String,
    pub data: Vec<T>,
}

/// The directory `scripts/fetch-bench-data.sh` writes to.
#[must_use]
pub fn data_dir() -> PathBuf {
    env::var_os("PIVCO_BENCH_DATA").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.bench-data"),
        PathBuf::from,
    )
}

fn cap(var: &str, default: usize) -> usize {
    match env::var(var) {
        Ok(v) => match v.parse::<usize>() {
            Ok(0) => usize::MAX,
            Ok(n) => n,
            Err(_) => panic!("{var}={v} is not a number"),
        },
        Err(_) => default,
    }
}

fn read_dir(sub: &str) -> Vec<(String, Vec<u8>)> {
    let dir = data_dir().join(sub);
    let Ok(entries) = fs::read_dir(&dir) else {
        eprintln!(
            "pivco-bench: no inputs in {}; run scripts/fetch-bench-data.sh",
            dir.display()
        );
        return Vec::new();
    };
    let mut files: Vec<(String, Vec<u8>)> = entries
        .map(|e| e.expect("read data directory").path())
        .filter(|p| p.is_file() && p.extension().is_none_or(|e| e != "tmp"))
        .map(|p| {
            let name = p
                .file_name()
                .expect("file name")
                .to_string_lossy()
                .into_owned();
            let data = fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            (name, data)
        })
        .collect();
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
}

/// The byte inputs every run uses unless `PIVCO_BENCH_INPUTS=all`, CodSpeed included. They are
/// chosen to span the compression ratios of the whole set rather than its file types: the text
/// inputs all compress 1.4-1.8x, so one stands for them.
///
/// | Input | Shape | `PH` ratio |
/// |---|---|---:|
/// | `silesia.mozilla` | Executable, near-uniform bytes | 1.2 |
/// | `silesia.dickens` | English prose, standing for every text input | 1.75 |
/// | `hits.IsRefresh.u8` | Binary flag, two symbols | 8 |
/// | `hits.AdvEngineID.u8` | Very skewed enum, where `PHA` gains most over `PH` | 7.7 |
/// | `hits.CounterID.u8` | Near-constant sorted column, mostly flat runs | 62 |
pub const DEFAULT_BYTE_INPUTS: &[&str] = &[
    "hits.AdvEngineID.u8",
    "hits.CounterID.u8",
    "hits.IsRefresh.u8",
    "silesia.dickens",
    "silesia.mozilla",
];

/// Byte streams: the C repository's datasets (`ref.*`), Silesia (`silesia.*`), ClickBench
/// strings, and ClickBench integer columns that fit a byte (`hits.*`, `hits.*.u8`). Only
/// [`DEFAULT_BYTE_INPUTS`] unless `PIVCO_BENCH_INPUTS=all`.
pub fn byte_inputs() -> &'static [Input<u8>] {
    static INPUTS: OnceLock<Vec<Input<u8>>> = OnceLock::new();
    INPUTS.get_or_init(|| {
        let max = cap("PIVCO_BENCH_MAX_BYTES", DEFAULT_MAX_BYTES);
        let all = match env::var("PIVCO_BENCH_INPUTS") {
            Ok(v) if v == "all" => true,
            Ok(v) if v == "default" => false,
            Ok(v) => panic!("PIVCO_BENCH_INPUTS={v} is not `all` or `default`"),
            Err(_) => false,
        };
        read_dir("bytes")
            .into_iter()
            .filter(|(name, _)| all || DEFAULT_BYTE_INPUTS.contains(&name.as_str()))
            .map(|(name, mut data)| {
                data.truncate(max);
                Input { name, data }
            })
            .collect()
    })
}

/// ClickBench integer columns after frame-of-reference, and dictionary codes of string columns.
/// Names drop the `.u64` suffix.
pub fn int_inputs() -> &'static [Input<u64>] {
    static INPUTS: OnceLock<Vec<Input<u64>>> = OnceLock::new();
    INPUTS.get_or_init(|| {
        let max = cap("PIVCO_BENCH_MAX_ROWS", DEFAULT_MAX_ROWS);
        read_dir("ints")
            .into_iter()
            .map(|(name, raw)| {
                let name = name.strip_suffix(".u64").unwrap_or(&name).to_owned();
                let data = raw
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .take(max)
                    .map(|&c| u64::from_le_bytes(c))
                    .collect();
                Input { name, data }
            })
            .collect()
    })
}

/// The C reference's one-shot byte API (`pivcohuf_file.h`), built by `build.rs`.
#[cfg(pivco_c)]
pub mod c {
    use core::ffi::c_int;
    use core::ffi::c_void;

    use pivco::DEFAULT_BYTE_BLOCK_SIZE;
    use pivco::JointEffort;

    const PIVCOHUF_OK: c_int = 0;

    /// Matches `pivco_cfg_t` in `pivco_huffman.h` (at commit `16b48fcf`).
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PivcoCfg {
        tree_mode: c_int,
        effort: c_int,
        fse_enabled: c_int,
        fse_static_enabled: c_int,
        fse_nibble_enabled: c_int,
        fse_k1_enabled: c_int,
        fse_k2_enabled: c_int,
        fse_dhuf0_enabled: c_int,
        fse_dnph_enabled: c_int,
        fse_snph_enabled: c_int,
        flat_layout: c_int,
        krt: c_int,
        shake_steps: c_int,
    }

    unsafe extern "C" {
        static pivco_cfg_default: PivcoCfg;
        fn pivcohuf_compress_bound(in_len: usize) -> usize;
        fn pivcohuf_compress_cfg(
            input: *const u8,
            in_len: usize,
            out: *mut u8,
            out_len: *mut usize,
            cfg: *const PivcoCfg,
            block_size: usize,
            timing: *mut c_void,
        ) -> c_int;
        fn pivcohuf_decompress(
            input: *const u8,
            in_len: usize,
            out: *mut u8,
            out_len: *mut usize,
        ) -> c_int;
    }

    /// The most bytes `compress` can write for `len` input bytes.
    #[must_use]
    pub fn compress_bound(len: usize) -> usize {
        // SAFETY: a pure function of its argument.
        unsafe { pivcohuf_compress_bound(len) }
    }

    /// Compresses `input` into `out`, which must hold `compress_bound(input.len())` bytes, and
    /// returns the encoded length. `pha` selects the ANS-coded bitmaps.
    ///
    /// # Panics
    /// If `out` is too small or the C side reports an error.
    pub fn compress(input: &[u8], pha: bool, out: &mut [u8]) -> usize {
        compress_with_effort(input, pha, JointEffort::Plain, out)
    }

    /// Compresses `input` into `out` with explicit `pha` and `effort` settings via
    /// `pivcohuf_compress_cfg`, returning the encoded length.
    ///
    /// # Panics
    /// If `out` is too small or the C side reports an error.
    pub fn compress_with_effort(
        input: &[u8],
        pha: bool,
        effort: JointEffort,
        out: &mut [u8],
    ) -> usize {
        assert!(out.len() >= compress_bound(input.len()));
        // SAFETY: `pivco_cfg_default` is a read-only `const pivco_cfg_t` exported by
        // `libpivco_huffman`.
        let mut cfg = unsafe { pivco_cfg_default };
        cfg.fse_enabled = c_int::from(pha);
        cfg.effort = match effort {
            JointEffort::Plain => 0,  // PIVCO_EFFORT_PLAIN
            JointEffort::Coarse => 1, // PIVCO_EFFORT_BALANCED
            JointEffort::Auto => 2,   // PIVCO_EFFORT_FASTER_DECOMPRESS
            JointEffort::Exact => 3,  // PIVCO_EFFORT_FASTEST_DECOMPRESS
            _ => 0,
        };
        let mut len = out.len();
        // SAFETY: all pointers are valid for the lengths passed with them, `timing` is nullable,
        // and the C side writes at most `len` bytes to `out`.
        let rc = unsafe {
            pivcohuf_compress_cfg(
                input.as_ptr(),
                input.len(),
                out.as_mut_ptr(),
                &raw mut len,
                &raw const cfg,
                DEFAULT_BYTE_BLOCK_SIZE,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(rc, PIVCOHUF_OK, "pivcohuf_compress_cfg failed");
        len
    }

    /// Decompresses `encoded` into `out` and returns the decoded length.
    ///
    /// # Panics
    /// If `out` is too small or the stream is invalid.
    pub fn decompress(encoded: &[u8], out: &mut [u8]) -> usize {
        let mut len = out.len();
        // SAFETY: both pointers are valid for the lengths passed with them, and the C side
        // writes at most `len` bytes to `out`.
        let rc = unsafe {
            pivcohuf_decompress(
                encoded.as_ptr(),
                encoded.len(),
                out.as_mut_ptr(),
                &raw mut len,
            )
        };
        assert_eq!(rc, PIVCOHUF_OK, "pivcohuf_decompress failed");
        len
    }
}
