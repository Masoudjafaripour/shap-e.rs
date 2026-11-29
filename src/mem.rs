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
