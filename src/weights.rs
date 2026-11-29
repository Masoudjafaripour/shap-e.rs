//! SafeTensors checkpoint loading.
//!
//! Tensors keep their stored dtype and their PyTorch state_dict names. Loading is
//! split into two timed phases: reading the file into host tensors, and copying
//! them to the target device.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};

/// One checkpoint file (e.g. `text_cond.safetensors`).
pub struct Checkpoint {
    pub name: String,
    pub tensors: HashMap<String, Tensor>,
}

impl Checkpoint {
    /// Read all tensors from `path` into host memory (memory-mapped read).
    pub fn load_host(name: &str, path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let tensors = candle_core::safetensors::load(path, &Device::Cpu)
            .with_context(|| format!("loading {}", path.display()))?;
        Ok(Self { name: name.to_string(), tensors })
    }

    /// Load each tensor from the memory-mapped file straight to `device`, one at a
    /// time, so no full host copy of the checkpoint is ever held. Lower peak RSS
    /// than `load_host` + `to_device`, but read and transfer cannot be timed apart.
    pub fn load_direct(name: &str, path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let path = path.as_ref();
        let tensors = candle_core::safetensors::load(path, device)
            .with_context(|| format!("loading {}", path.display()))?;
        Ok(Self { name: name.to_string(), tensors })
    }

    /// Load only the tensors whose names start with one of `prefixes` (memory-mapped;
    /// the rest of the file is never read).
    pub fn load_subset(name: &str, path: impl AsRef<Path>, prefixes: &[&str], device: &Device) -> Result<Self> {
        let path = path.as_ref();
        // SAFETY: the file is not modified while mapped.
        let st = unsafe { candle_core::safetensors::MmapedSafetensors::new(path) }
            .with_context(|| format!("mapping {}", path.display()))?;
        let mut tensors = HashMap::new();
        for (k, _) in st.tensors() {
            if prefixes.iter().any(|p| k.starts_with(p)) {
                tensors.insert(k.clone(), st.load(&k, device)?);
            }
        }
        if tensors.is_empty() {
            bail!("{}: no tensors match {prefixes:?}", path.display());
        }
        Ok(Self { name: name.to_string(), tensors })
    }

    /// Load `path` onto `device` (the low-memory direct path).
    pub fn load(name: &str, path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        Self::load_direct(name, path, device)
    }

    /// Copy every tensor to `device` (no-op copy for CPU -> CPU).
    pub fn to_device(self, device: &Device) -> Result<Self> {
        let tensors = self
            .tensors
            .into_iter()
            .map(|(k, t)| Ok((k, t.to_device(device)?)))
            .collect::<Result<_>>()?;
        Ok(Self { name: self.name, tensors })
    }

    pub fn n_params(&self) -> usize {
        self.tensors.values().map(Tensor::elem_count).sum()
    }

    pub fn n_bytes(&self) -> usize {
        self.tensors.values().map(|t| t.elem_count() * t.dtype().size_in_bytes()).sum()
    }

    pub fn dtype_counts(&self) -> BTreeMap<String, usize> {
        let mut m = BTreeMap::new();
        for t in self.tensors.values() {
            *m.entry(format!("{:?}", t.dtype())).or_default() += 1;
        }
        m
    }

    /// Parameter count grouped by the first `depth` dot-separated name components.
    pub fn param_groups(&self, depth: usize) -> BTreeMap<String, (usize, usize)> {
        let mut m: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for (k, t) in &self.tensors {
            let prefix = k.split('.').take(depth).collect::<Vec<_>>().join(".");
            let e = m.entry(prefix).or_default();
            e.0 += 1;
            e.1 += t.elem_count();
        }
        m
    }

    /// Fetch a tensor, checking its shape.
    pub fn get(&self, name: &str, shape: &[usize]) -> Result<&Tensor> {
        let t = self.tensors.get(name).with_context(|| format!("{}: missing tensor {name}", self.name))?;
        if t.dims() != shape {
            bail!("{}: {name} has shape {:?}, expected {shape:?}", self.name, t.dims());
        }
        Ok(t)
    }

    /// Cast floating-point tensors to `dtype` (e.g. the mixed fp16/fp32 CLIP
    /// checkpoint to a single dtype). Integer tensors are left alone.
    pub fn cast_floats(self, dtype: DType) -> Result<Self> {
        let tensors = self
            .tensors
            .into_iter()
            .map(|(k, t)| {
                let t = if t.dtype().is_float() { t.to_dtype(dtype)? } else { t };
                Ok((k, t))
            })
            .collect::<Result<_>>()?;
        Ok(Self { name: self.name, tensors })
    }
}
