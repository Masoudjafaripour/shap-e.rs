"""PyTorch weight-loading reference for comparison with `shap-e-rs bench-load`.

Times the same phases per checkpoint: reading to host, then copying to the device.
Run one checkpoint per process so peak RSS is not shared between them:

  .venv/bin/python load_bench.py --device cuda --only text_cond --format pt
  .venv/bin/python load_bench.py --device cuda --only text_cond --format safetensors
"""

import argparse
import json
import resource
import time
from pathlib import Path

import psutil
import torch

ROOT = Path(__file__).resolve().parents[2]
PT = {
    "text_cond": Path(__file__).parent / "shap_e_model_cache/text_cond.pt",
    "transmitter": Path(__file__).parent / "shap_e_model_cache/transmitter.pt",
}


def read(name, fmt):
    if fmt == "pt":
        return torch.load(PT[name], map_location="cpu", weights_only=True)
    from safetensors.torch import load_file

    return load_file(str(ROOT / "weights" / f"{name}.safetensors"), device="cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", required=True)
    ap.add_argument("--format", choices=["pt", "safetensors"], default="pt")
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.zeros(1, device=dev)
        torch.cuda.synchronize()
    rows = []
    for rep in range(a.repeats):
        t0 = time.perf_counter()
        sd = read(a.only, a.format)
        t_read = time.perf_counter() - t0
        t1 = time.perf_counter()
        sd = {k: v.to(dev) for k, v in sd.items()}
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_xfer = time.perf_counter() - t1
        rows.append({
            "checkpoint": a.only, "format": a.format, "rep": rep, "device": a.device,
            "read_s": round(t_read, 4), "to_device_s": round(t_xfer, 4),
            "rss_after_mib": round(psutil.Process().memory_info().rss / 2**20),
            "rss_peak_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
            "cuda_allocated_mib": round(torch.cuda.memory_allocated() / 2**20) if dev.type == "cuda" else None,
        })
        del sd
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
