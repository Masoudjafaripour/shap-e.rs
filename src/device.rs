//! Device selection: `cpu`, `cuda` or `cuda:N`.

use anyhow::{Result, bail};
use candle_core::Device;

pub fn parse_device(spec: &str) -> Result<Device> {
    match spec {
        "cpu" => Ok(Device::Cpu),
        s if s == "cuda" || s.starts_with("cuda:") => {
            let ordinal = match s.strip_prefix("cuda:") {
                Some(n) => n.parse()?,
                None => 0,
            };
            cuda(ordinal)
        }
        other => bail!("unknown device '{other}' (expected cpu, cuda or cuda:N)"),
    }
}

#[cfg(feature = "cuda")]
fn cuda(ordinal: usize) -> Result<Device> {
    Ok(Device::new_cuda(ordinal)?)
}

#[cfg(not(feature = "cuda"))]
fn cuda(_ordinal: usize) -> Result<Device> {
    bail!("this binary was built without CUDA; rebuild with `--features cuda`")
}

/// Block until all queued work on `device` has finished (needed for honest timing).
pub fn sync(device: &Device) -> Result<()> {
    device.synchronize()?;
    Ok(())
}
