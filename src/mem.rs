//! Process memory probes (Linux): host RSS from /proc, GPU memory used by *this*
//! process via nvidia-smi (other processes sharing the GPU are excluded).

use std::process::Command;

/// (current RSS, peak RSS) in MiB, from /proc/self/status.
pub fn rss_mib() -> Option<(f64, f64)> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let field = |name: &str| -> Option<f64> {
        let line = status.lines().find(|l| l.starts_with(name))?;
        let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kb / 1024.0)
    };
    Some((field("VmRSS:")?, field("VmHWM:")?))
}

/// GPU memory (MiB) attributed to this process, as reported by nvidia-smi.
/// Includes the CUDA context (~few hundred MiB), not just tensors.
pub fn gpu_mib_this_process() -> Option<f64> {
    let out = Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    let pid = std::process::id().to_string();
    String::from_utf8_lossy(&out.stdout).lines().find_map(|l| {
        let mut it = l.split(',').map(str::trim);
        (it.next()? == pid).then(|| it.next()?.parse().ok())?
    })
}

/// High-water marks of the CUDA default memory pool, which Candle allocates from
/// (`cuMemAllocAsync`). `used_high` is the peak bytes held by live allocations —
/// the analogue of PyTorch's `torch.cuda.max_memory_allocated()`; `reserved_high`
/// is the peak pool size. nvidia-smi cannot see these peaks because the pool
/// returns freed memory to the driver at synchronisation points.
#[cfg(feature = "cuda")]
pub mod cuda_pool {
    use candle_core::cuda_backend::cudarc::driver::sys;

    fn pool(ordinal: i32) -> Option<sys::CUmemoryPool> {
        unsafe {
            let mut dev: sys::CUdevice = 0;
            if sys::cuDeviceGet(&mut dev, ordinal) != sys::CUresult::CUDA_SUCCESS {
                return None;
            }
            let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
            (sys::cuDeviceGetDefaultMemPool(&mut pool, dev) == sys::CUresult::CUDA_SUCCESS).then_some(pool)
        }
    }

    fn get(ordinal: i32, attr: sys::CUmemPool_attribute) -> Option<u64> {
        let p = pool(ordinal)?;
        let mut v: u64 = 0;
        let r = unsafe { sys::cuMemPoolGetAttribute(p, attr, &mut v as *mut u64 as *mut _) };
        (r == sys::CUresult::CUDA_SUCCESS).then_some(v)
    }

    /// (current used, peak used, peak reserved) in MiB.
    pub fn stats_mib(ordinal: i32) -> Option<(f64, f64, f64)> {
        use sys::CUmemPool_attribute::*;
        let m = |v: u64| v as f64 / 1048576.0;
        Some((
            m(get(ordinal, CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?),
            m(get(ordinal, CU_MEMPOOL_ATTR_USED_MEM_HIGH)?),
            m(get(ordinal, CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH)?),
        ))
    }

    /// Reset both high-water marks to the current values.
    pub fn reset_peaks(ordinal: i32) {
        use sys::CUmemPool_attribute::*;
        if let Some(p) = pool(ordinal) {
            for a in [CU_MEMPOOL_ATTR_USED_MEM_HIGH, CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH] {
                let mut zero: u64 = 0;
                unsafe { sys::cuMemPoolSetAttribute(p, a, &mut zero as *mut u64 as *mut _) };
            }
        }
    }
}
