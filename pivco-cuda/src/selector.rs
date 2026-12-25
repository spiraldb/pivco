// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Offline selection of complete streams with an optional GPU timing pass.
//! CPU and GPU share the search space and size constraint with independent weights.
//!
//! Both targets are scored the same way: encode each candidate with the ordinary encoder, take
//! one feature vector from its plan (`crate::features`), and weight it with that target's row
//! of the calibration. Only the weights differ, so the CPU and GPU predictions are comparable
//! and [`Target::Shared`] can trade one against the other.
//!
//! Selection is host-only. The items marked `cfg(feature = "cuda")` are the optional second
//! pass, which times finalists on a real device.

#[cfg(feature = "cuda")]
use alloc::vec;
use alloc::{boxed::Box, collections::BTreeMap, string::String, vec::Vec};
use serde_json::Value;

use crate::candidates;

type Result<T> = core::result::Result<T, Box<dyn core::error::Error>>;

/// Default GPU allowance above the smallest complete file in the pool.
pub const BALANCED_BUDGET_PCT: u32 = 10;
/// Compression-focused GPU allowance, passed to [select] as an explicit budget.
pub const COMPACT_BUDGET_PCT: u32 = 5;

// Keep this in sync with the held-out GPU scoring in tools/oracle/gpu.py.
const GPU_TIME_FACTOR: f64 = 1.01;

/// After sorting by predicted time, favor smaller files within 1% of the
/// fastest remaining prediction. Anchor each band at its fastest member.
/// Pairwise approximate comparisons would be non-transitive.
fn prefer_compact<T>(mut sorted: &mut [([f64; 2], usize, T)]) {
    while let Some(first) = sorted.first() {
        let cutoff = first.0[1] * GPU_TIME_FACTOR;
        let end = sorted.partition_point(|r| r.0[1] <= cutoff);
        let (band, rest) = sorted.split_at_mut(end);
        band.sort_by_key(|r| r.1);
        sorted = rest;
    }
}

/// Execution target for this column.
#[derive(Clone, Copy)]
pub enum Target {
    Cpu,
    Gpu,
    /// Minimize the worst relative decode time across CPU and GPU.
    Shared,
}

/// A distinct serialized container, ordered by the target objective.
pub struct Pick {
    pub name: String,
    pub wire: Vec<u8>,
    /// For Shared this is the sum for one sequential decode on each device.
    pub predicted_ns: f64,
    /// Times relative to each device's best eligible prediction, for Shared only.
    pub relative_times: Option<[f64; 2]>,
}

/// Every pick satisfies the inclusive serialized byte limit.
pub struct Selection {
    pub budget_pct: u32,
    pub minimum_bytes: usize,
    pub limit_bytes: usize,
    pub picks: Vec<Pick>,
}

fn predict(weights: &Value, features: &BTreeMap<&str, u64>) -> Result<f64> {
    let weights = weights.as_object().ok_or("missing target model")?;
    if weights.len() != features.len() {
        return Err("unexpected model terms".into());
    }
    let mut score = 0.;
    for (&name, &count) in features {
        let w = weights
            .get(name)
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v >= 0.)
            .ok_or("invalid or missing weight")?;
        score += w * count as f64;
    }
    if !score.is_finite() || !weights.values().any(|v| v.as_f64().is_some_and(|w| w > 0.)) {
        return Err("invalid calibration".into());
    }
    Ok(score)
}

/// Score all presets from the calibration and return at most `top` distinct files.
/// GPU selection defaults to [BALANCED_BUDGET_PCT]. Use `Some(COMPACT_BUDGET_PCT)`
/// for tighter storage or `Some(0)` for the minimum. Within 1% of the best
/// eligible GPU time, smaller files win. CPU and shared selection default
/// to the calibration budget. Mixed pools can produce unordered trees.
pub fn select(
    data: &[u8],
    model: &Value,
    target: Target,
    budget_pct: Option<u32>,
    top: usize,
) -> Result<Selection> {
    if top == 0 || data.is_empty() || model["schema"] != "paired-v1" {
        return Err("need a paired-v1 model, nonempty input and positive TOP_K".into());
    }
    let pct = match budget_pct {
        Some(pct) => pct,
        None if matches!(target, Target::Gpu) => BALANCED_BUDGET_PCT,
        None => u32::try_from(model["budget_pct"].as_u64().ok_or("missing budget")?)?,
    };
    let config = &model["identity"];
    let family = config["family"]
        .as_str()
        .filter(|s| matches!(*s, "ph" | "pha" | "mixed"))
        .ok_or("invalid model family")?;
    let block = config["block"]
        .as_u64()
        .filter(|n| (1..=32768).contains(n))
        .ok_or("invalid block size")? as usize;
    let sweep = config["sweep"].as_bool().ok_or("missing sweep setting")?;
    let mut scored = Vec::new();
    // Keep only metadata while finding the actual minimum. Rebuild finalists
    // to avoid retaining a full column per candidate.
    for candidate in candidates::build(data, family, block, sweep)? {
        let encoded = candidate.encode(data)?;
        let features = crate::features(encoded.as_view())?;
        let estimate = |key: &str| predict(&model["weights"][key], &features);
        let times = match target {
            Target::Cpu => [estimate("cpu")?, 0.0],
            Target::Gpu => [0.0, estimate("gpu")?],
            Target::Shared => [estimate("cpu")?, estimate("gpu")?],
        };
        scored.push((times, encoded.serialized_len(), candidate));
    }
    let floor = scored.iter().map(|r| r.1).min().ok_or("empty pool")?;
    let limit = floor
        .saturating_add(((floor as u128 * u128::from(pct)) / 100).min(usize::MAX as u128) as usize);
    scored.retain(|r| r.1 <= limit);
    // Normalize only after applying the size constraint. A fast stream over
    // budget must not shift the tradeoff between the two devices.
    let mut best = [f64::INFINITY; 2];
    for (times, _, _) in &scored {
        for i in 0..2 {
            best[i] = best[i].min(times[i]);
        }
    }
    let relative = |t: [f64; 2]| [t[0] / best[0].max(1.), t[1] / best[1].max(1.)];
    let score = |t: [f64; 2]| match target {
        Target::Cpu => t[0],
        Target::Gpu => t[1],
        Target::Shared => {
            let [cpu, gpu] = relative(t);
            cpu.max(gpu)
        }
    };
    scored.sort_by(|a, b| score(a.0).total_cmp(&score(b.0)).then(a.1.cmp(&b.1)));
    if matches!(target, Target::Gpu) {
        prefer_compact(&mut scored);
    }
    let mut picks: Vec<Pick> = Vec::new();
    for (times, bytes, candidate) in scored {
        let encoded = candidate.encode(data)?;
        let wire = encoded.to_bytes()?;
        if picks.iter().any(|p| p.wire == wire) {
            continue;
        }
        if wire.len() != bytes || encoded.decode()? != data {
            return Err("candidate replay failed".into());
        }
        picks.push(Pick {
            name: candidate.name,
            wire,
            predicted_ns: times[0] + times[1],
            relative_times: matches!(target, Target::Shared).then(|| relative(times)),
        });
        if picks.len() == top {
            break;
        }
    }
    Ok(Selection {
        budget_pct: pct,
        minimum_bytes: floor,
        limit_bytes: limit,
        picks,
    })
}

/// A size-capped layout search on an actual GPU. Timings are median
/// nanoseconds per resident decode, including all kernel launches.
#[cfg(feature = "cuda")]
pub struct LayoutTrial {
    pub name: String,
    pub wire: Vec<u8>,
    pub original_ns: f64,
    pub measured_ns: f64,
    pub tested: usize,
}

/// Search additional mixed PHA layouts without increasing the selected
/// file size. An unordered tree can win. Only use for full byte decode.
/// Keep the original unless a new layout is at least 3% faster in screening.
#[cfg(feature = "cuda")]
pub fn tune_layout(data: &[u8], original: &Pick) -> Result<LayoutTrial> {
    use crate::{CudaDecoder, Kernel};
    use pivco::EncodedBytes;

    let mut output = vec![0; data.len()];
    let mut measure = |encoded: &EncodedBytes| -> Result<f64> {
        if encoded.len() != data.len() {
            return Err("layout length differs from input".into());
        }
        let mut decoder = CudaDecoder::new(encoded.as_view())?;
        let mut samples = [0.; 5];
        for sample in &mut samples {
            *sample = decoder.time_device_graph(Kernel::Specialized, 8, &mut output)? * 1e6;
            if !sample.is_finite() || *sample <= 0. || output != data {
                return Err("invalid GPU layout replay".into());
            }
        }
        samples.sort_by(f64::total_cmp);
        Ok(samples[2])
    };
    let original_ns = measure(&EncodedBytes::from_bytes(&original.wire)?)?;
    let mut best = LayoutTrial {
        name: original.name.clone(),
        wire: original.wire.clone(),
        measured_ns: original_ns,
        original_ns,
        tested: 1,
    };
    for candidate in candidates::compression_layouts(data) {
        let encoded = candidate.encode(data)?;
        let bytes = encoded.serialized_len();
        if bytes > original.wire.len() {
            continue;
        }
        let wire = encoded.to_bytes()?;
        if wire.len() != bytes {
            return Err("layout size mismatch".into());
        }
        if wire == original.wire || wire == best.wire {
            continue;
        }
        let ns = measure(&encoded)?;
        best.tested += 1;
        if ns * 1.03 <= original_ns && (ns, bytes) < (best.measured_ns, best.wire.len()) {
            best.name = candidate.name;
            best.wire = wire;
            best.measured_ns = ns;
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pivco::EncodedBytes;
    use serde_json::json;

    #[test]
    fn gpu_ties_favor_size_without_chaining() {
        let mut rows = [
            ([0., 100.], 109, "fast"),
            ([0., 101.], 104, "compact"),
            ([0., 101.], 104, "equal"),
            ([0., 102.], 100, "outside"),
        ];
        prefer_compact(&mut rows);
        assert_eq!(rows.map(|r| r.2), ["compact", "equal", "fast", "outside"]);
    }

    #[test]
    fn gpu_presets_limit_complete_files_independently_of_training() {
        let (data, model) = fixture();
        for (argument, expected) in [(None, 10), (Some(COMPACT_BUDGET_PCT), 5), (Some(0), 0)] {
            let selection = select(&data, &model, Target::Gpu, argument, 10).unwrap();
            assert_eq!(selection.budget_pct, expected);
            assert_eq!(
                selection.limit_bytes,
                selection.minimum_bytes * (100 + expected as usize) / 100
            );
            assert!(!selection.picks.is_empty());
            assert!(
                selection
                    .picks
                    .iter()
                    .all(|r| r.wire.len() <= selection.limit_bytes)
            );
            assert_eq!(selection.picks[0].wire.len(), selection.minimum_bytes);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn layout_tuning_respects_size_and_speed_limits() -> Result<()> {
        let (data, model) = fixture();
        let selection = select(&data, &model, Target::Gpu, Some(10), 1)?;
        let original = &selection.picks[0];
        let trial = tune_layout(&data, original)?;
        assert!(trial.wire.len() <= original.wire.len());
        assert_eq!(EncodedBytes::from_bytes(&trial.wire)?.decode()?, data);
        if trial.wire == original.wire {
            assert_eq!(trial.measured_ns, trial.original_ns);
        } else {
            assert!(trial.measured_ns * 1.03 <= trial.original_ns);
        }
        Ok(())
    }

    fn fixture() -> (Vec<u8>, Value) {
        let data: Vec<_> = (0..14003)
            .map(|i| if i % 7 > 1 { 0 } else { (i % 19) as u8 })
            .collect();
        let stream = EncodedBytes::encode(&data, pivco::ByteOptions::pha()).unwrap();
        let mut terms = crate::features(stream.as_view()).unwrap();
        for value in terms.values_mut() {
            *value = 0;
        }
        terms.insert("output", 1);
        let model = json!({"schema":"paired-v1","budget_pct":0,
            "identity":{"family":"mixed","sweep":false,"block":4096},
            "weights":{"cpu":terms,"gpu":terms}});
        (data, model)
    }

    #[test]
    fn uses_calibrated_budget_and_returns_distinct_streams() {
        let (data, mut model) = fixture();
        model["weights"]["cpu"]["output"] = json!(2);
        let result = select(&data, &model, Target::Cpu, None, 3).unwrap();
        assert_eq!(result.limit_bytes, result.minimum_bytes);
        assert_eq!(result.picks[0].wire.len(), result.minimum_bytes);
        assert_eq!(result.picks[0].predicted_ns, 2.0 * data.len() as f64);
        let other = select(&data, &model, Target::Gpu, Some(50), 100).unwrap();
        assert_eq!(
            other.limit_bytes,
            result.minimum_bytes + result.minimum_bytes / 2
        );
        assert!(other.picks.len() > 1);
        for (i, pick) in other.picks.iter().enumerate() {
            assert!(pick.wire.len() <= other.limit_bytes);
            assert_eq!(pick.predicted_ns, data.len() as f64);
            assert_eq!(pivco::decompress_bytes(&pick.wire).unwrap(), data);
            assert!(other.picks[..i].iter().all(|p| p.wire != pick.wire));
        }
    }

    #[test]
    fn shared_uses_each_devices_own_baseline() {
        let (data, mut model) = fixture();
        model["weights"]["cpu"]["output"] = json!(1000);
        let result = select(&data, &model, Target::Shared, None, 1).unwrap();
        assert_eq!(result.picks[0].relative_times, Some([1., 1.]));
        assert_eq!(result.picks[0].wire.len(), result.minimum_bytes);
        model["weights"]["gpu"] = Value::Null;
        assert!(select(&data, &model, Target::Shared, None, 1).is_err());
        assert!(select(&data, &model, Target::Cpu, None, 1).is_ok());
    }

    #[test]
    fn rejects_missing_negative_and_empty_calibrations() {
        let (data, mut model) = fixture();
        for weight in [Value::Null, json!(-1), json!(0)] {
            model["weights"]["cpu"]["output"] = weight;
            assert!(select(&data, &model, Target::Cpu, None, 1).is_err());
        }
        assert!(select(&data, &model, Target::Gpu, None, 0).is_err());
    }
}
