//! Verification of loaded checkpoints against `weights/reference.json`, which the
//! Python converter computes from the original PyTorch tensors.

use std::collections::HashMap;
use std::path::Path;

use anyhow::Result;
use candle_core::{DType, Tensor};
use serde::Deserialize;

use crate::weights::Checkpoint;

#[derive(Debug, Deserialize)]
pub struct CheckpointRef {
    pub file: String,
    pub n_tensors: usize,
    pub n_params: usize,
    pub tensors: HashMap<String, TensorRef>,
}

#[derive(Debug, Deserialize)]
pub struct TensorRef {
    pub shape: Vec<usize>,
    pub dtype: String,
    pub numel: usize,
    pub sum: f64,
    pub abs_sum: f64,
    pub sample_idx: Vec<usize>,
    pub sample_val: Vec<f64>,
}

pub fn load_reference(path: impl AsRef<Path>) -> Result<HashMap<String, CheckpointRef>> {
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

/// Candle dtype name -> PyTorch dtype name.
pub fn torch_dtype_name(d: DType) -> &'static str {
    match d {
        DType::F32 => "float32",
        DType::F16 => "float16",
        DType::BF16 => "bfloat16",
        DType::F64 => "float64",
        DType::I64 => "int64",
        DType::U8 => "uint8",
        DType::U32 => "uint32",
        _ => "other",
    }
}

#[derive(Debug, Default)]
pub struct Report {
    pub checked: usize,
    pub max_sum_rel_err: f64,
    pub errors: Vec<String>,
}

impl Report {
    pub fn ok(&self) -> bool {
        self.errors.is_empty()
    }
}

/// Relative tolerance for the full-tensor sums. Sample values must match exactly;
/// sums only differ by f64 reduction order between PyTorch and Candle.
const SUM_RTOL: f64 = 1e-9;

fn rel_err(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-12)
}

/// Check names, shapes, dtypes, sampled values (exact) and sums (tolerance).
/// Works on any device; values are reduced on-device in f64 then copied back.
pub fn verify(ckpt: &Checkpoint, reference: &CheckpointRef) -> Result<Report> {
    let mut r = Report::default();
    for name in reference.tensors.keys() {
        if !ckpt.tensors.contains_key(name) {
            r.errors.push(format!("missing tensor {name}"));
        }
    }
    for name in ckpt.tensors.keys() {
        if !reference.tensors.contains_key(name) {
            r.errors.push(format!("unexpected tensor {name}"));
        }
    }
    if ckpt.n_params() != reference.n_params {
        r.errors.push(format!("n_params {} != reference {}", ckpt.n_params(), reference.n_params));
    }

    let mut names: Vec<_> = reference.tensors.keys().collect();
    names.sort();
    for name in names {
        let (Some(t), Some(want)) = (ckpt.tensors.get(name), reference.tensors.get(name)) else { continue };
        r.checked += 1;
        if t.dims() != want.shape.as_slice() {
            r.errors.push(format!("{name}: shape {:?} != {:?}", t.dims(), want.shape));
            continue;
        }
        if torch_dtype_name(t.dtype()) != want.dtype {
            r.errors.push(format!("{name}: dtype {:?} != {}", t.dtype(), want.dtype));
        }
        let flat = t.flatten_all()?.to_dtype(DType::F64)?;
        let idx: Vec<u32> = want.sample_idx.iter().map(|&i| i as u32).collect();
        let idx = Tensor::new(idx.as_slice(), t.device())?;
        let got = flat.index_select(&idx, 0)?.to_vec1::<f64>()?;
        for ((i, g), w) in want.sample_idx.iter().zip(&got).zip(&want.sample_val) {
            if g != w {
                r.errors.push(format!("{name}[{i}]: {g} != {w}"));
            }
        }
        let sum = flat.sum_all()?.to_scalar::<f64>()?;
        let abs_sum = flat.abs()?.sum_all()?.to_scalar::<f64>()?;
        let e = rel_err(sum, want.sum).min((sum - want.sum).abs() / want.abs_sum.max(1e-12));
        let e_abs = rel_err(abs_sum, want.abs_sum);
        r.max_sum_rel_err = r.max_sum_rel_err.max(e).max(e_abs);
        if e > SUM_RTOL || e_abs > SUM_RTOL {
            r.errors.push(format!("{name}: sum {sum} vs {}, abs_sum {abs_sum} vs {}", want.sum, want.abs_sum));
        }
    }
    Ok(r)
}

/// Numerical agreement between a computed tensor and a reference.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Agreement {
    pub max_abs: f64,
    pub mean_abs: f64,
    /// ||a - b|| / ||b|| over the whole tensor
    pub rel_l2: f64,
    /// minimum cosine similarity over rows (last dim)
    pub min_cos: f64,
}

/// Compare `got` with `want` (any float dtypes/devices; computed in f64 on CPU).
pub fn agreement(got: &Tensor, want: &Tensor) -> Result<Agreement> {
    anyhow::ensure!(got.dims() == want.dims(), "shape {:?} != {:?}", got.dims(), want.dims());
    let cpu = candle_core::Device::Cpu;
    let g = got.to_device(&cpu)?.to_dtype(DType::F64)?;
    let w = want.to_device(&cpu)?.to_dtype(DType::F64)?;
    let last = *g.dims().last().unwrap_or(&1);
    let rows = g.elem_count() / last.max(1);
    let (g2, w2) = (g.reshape((rows, last))?, w.reshape((rows, last))?);
    let diff = (&g2 - &w2)?;
    let abs = diff.abs()?;
    let dot = (&g2 * &w2)?.sum(1)?;
    let ng = g2.sqr()?.sum(1)?.sqrt()?;
    let nw = w2.sqr()?.sum(1)?.sqrt()?;
    let cos = (dot / (ng * nw)?)?.to_vec1::<f64>()?;
    Ok(Agreement {
        max_abs: abs.max_all()?.to_scalar()?,
        mean_abs: abs.mean_all()?.to_scalar()?,
        rel_l2: diff.sqr()?.sum_all()?.sqrt()?.to_scalar::<f64>()? / w2.sqr()?.sum_all()?.sqrt()?.to_scalar::<f64>()?,
        min_cos: cos.into_iter().fold(f64::INFINITY, f64::min),
    })
}
