"""PyTorch reference timing/memory for Shap-E's CLIP text conditioning, to compare
with `shap-e-rs clip`. Uses upstream's FrozenImageCLIP (the class text300M uses),
so CUDA runs CLIP in fp16 and CPU in fp32, exactly as Shap-E does.

  .venv/bin/python clip_bench.py --device cuda --repeats 10
"""

import argparse
import json
import os
import resource
import subprocess
import time

import psutil
import torch
from shap_e.models.generation.pretrained_clip import FrozenImageCLIP

PROMPTS = ["a shark", "a red wooden chair", "an airplane"]


def gpu_mib_this_process():
    """GPU memory of this process per nvidia-smi (includes the CUDA context)."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repeats", type=int, default=10)
    a = ap.parse_args()
    dev = torch.device(a.device)
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    if dev.type == "cuda":
        torch.zeros(1, device=dev)
        sync()
    rss0 = psutil.Process().memory_info().rss / 2**20

    t0 = time.perf_counter()
    clip = FrozenImageCLIP(dev)  # cache dir: ./shap_e_model_cache (run from benchmarks/python)
    sync()
    t_load = time.perf_counter() - t0
    tok = clip.model._tokenize

    def timed(f):
        sync()
        t = time.perf_counter()
        out = f()
        sync()
        return time.perf_counter() - t, out

    first_tok, tokens = timed(lambda: tok(PROMPTS, truncate=True).to(dev))
    first_enc, _ = timed(lambda: clip.embed_text(PROMPTS))
    tok_t, enc_t = [], []
    for _ in range(a.repeats):
        tok_t.append(timed(lambda: tok(PROMPTS, truncate=True).to(dev))[0])
        enc_t.append(timed(lambda: clip.embed_text(PROMPTS))[0])
    med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
    print(json.dumps({
        "device": a.device, "clip_dtype": str(clip.model.clip_model.dtype),
        "load_s": round(t_load, 3),
        "first_call_s": {"tokenize": first_tok, "embed_text (tokenize+encode)": first_enc},
        "warm_median_s": {"tokenize": med(tok_t), "embed_text (tokenize+encode)": med(enc_t)},
        "memory_mib": {
            "rss_start": round(rss0), "rss_end": round(psutil.Process().memory_info().rss / 2**20),
            "rss_peak": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
            "cuda_allocated": round(torch.cuda.memory_allocated() / 2**20) if dev.type == "cuda" else None,
            "cuda_max_allocated": round(torch.cuda.max_memory_allocated() / 2**20) if dev.type == "cuda" else None,
            "gpu_process_nvidia_smi": gpu_mib_this_process() if dev.type == "cuda" else None,
        },
    }, indent=1))


if __name__ == "__main__":
    main()
