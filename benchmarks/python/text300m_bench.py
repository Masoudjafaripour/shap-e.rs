"""PyTorch reference benchmark for one text300M forward pass, to compare with
`shap-e-rs text300m --no-parity`. Same protocol: random inputs of the given batch,
`--warmup` untimed passes, then `--iters` passes each timed with
torch.cuda.synchronize() before and after. fp16 = torch.autocast (as sample_latents).

  .venv/bin/python text300m_bench.py --batch 2 --precision f16
  .venv/bin/python text300m_bench.py --batch 2 --precision f16 --profile   # op breakdown
"""

import argparse
import json
import os
import subprocess
import time

import torch
from shap_e.models.download import load_model


def gpu_mib_this_process():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                       "--format=csv,noheader,nounits"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    for line in out.splitlines():
        pid, mem = [x.strip() for x in line.split(",")]
        if int(pid) == os.getpid():
            return int(mem)
    return None


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--precision", choices=["f16", "f32"], default="f16")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda")
    t0 = time.perf_counter()
    model = load_model("text300M", device=dev)  # cache: ./shap_e_model_cache (run from benchmarks/python)
    torch.cuda.synchronize()
    t_load = time.perf_counter() - t0
    gpu_loaded = gpu_mib_this_process()

    b = a.batch
    x = torch.randn(b, model.d_latent, device=dev)
    t = torch.full((b,), 512, dtype=torch.long, device=dev)
    emb = torch.randn(b, 768, device=dev)
    fp16 = a.precision == "f16"

    def fwd():
        with torch.autocast("cuda", enabled=fp16):
            return model(x, t, embeddings=emb)

    allocated_before = torch.cuda.memory_allocated()  # weights (text300M f32 + attached CLIP) + inputs
    for _ in range(a.warmup):
        fwd()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(a.iters):
        torch.cuda.synchronize()
        s = time.perf_counter()
        fwd()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - s)
    times.sort()
    med = times[len(times) // 2]
    res = {
        "batch": b, "precision": a.precision, "load_s": round(t_load, 2), "warmup": a.warmup, "iters": a.iters,
        "median_ms": med * 1e3, "min_ms": times[0] * 1e3, "samples_per_s": b / med,
        "memory_mib": {
            "cuda_allocated_before_forward": round(allocated_before / 2**20),
            "cuda_max_allocated_forward": round(torch.cuda.max_memory_allocated() / 2**20),
            "gpu_after_load": gpu_loaded, "gpu_process_end": gpu_mib_this_process(),
        },
    }
    print(json.dumps(res))

    if a.profile:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                fwd()
            torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))
        # per-forward time by kernel category (same buckets as the Rust nsys summary)
        import re
        cats = {}
        for e in prof.key_averages():
            n, us = e.key, getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))
            if not us:
                continue
            if re.search(r"gemm|cutlass|xmma", n):
                c = "GEMM (cuBLAS/cutlass)"
            elif "softmax" in n:
                c = "softmax"
            elif "layer_norm" in n.lower():
                c = "LayerNorm"
            elif "gelu" in n.lower():
                c = "GELU"
            elif "Cat" in n or "Memcpy" in n or "copy" in n.lower():
                c = "copies + dtype casts (copy_ kernels)"
            elif "elementwise" in n:
                c = "elementwise (casts, adds, scale)"
            else:
                c = "other"
            cats[c] = cats.get(c, 0) + us
        for c, us in sorted(cats.items(), key=lambda x: -x[1]):
            print(f"{us / 5 / 1e3:7.2f} ms/fwd  {c}")
        print(f"{sum(cats.values()) / 5 / 1e3:7.2f} ms/fwd total kernel time")


if __name__ == "__main__":
    main()
