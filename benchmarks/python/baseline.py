"""Shap-E text-to-3D reference baseline (original PyTorch implementation, unmodified).

Measures per stage: model loading, latent diffusion inference, mesh extraction
(decode + marching cubes + PLY write), and peak memory. Writes meshes and a
results JSON for later comparison against shap-e-rs.

Usage: .venv/bin/python baseline.py [--device mps|cpu] [--out results/<name>]
"""

import argparse
import json
import os
import platform
import subprocess
import threading
import time
from pathlib import Path

import psutil
import torch

HERE = Path(__file__).resolve().parent
os.chdir(HERE)  # shap_e caches weights in ./shap_e_model_cache

from shap_e.diffusion.gaussian_diffusion import diffusion_from_config  # noqa: E402
from shap_e.diffusion.sample import sample_latents  # noqa: E402
from shap_e.models.download import load_config, load_model  # noqa: E402
from shap_e.util.notebooks import decode_latent_mesh  # noqa: E402

PROMPTS = [
    ("shark", "a shark", 0),
    ("chair", "a red wooden chair", 1),
    ("airplane", "an airplane", 2),
]

# Settings from the official sample_text_to_3d.ipynb, batch size 1.
SAMPLING = dict(
    guidance_scale=15.0,
    clip_denoised=True,
    use_fp16=True,
    use_karras=True,
    karras_steps=64,
    sigma_min=1e-3,
    sigma_max=160,
    s_churn=0,
)


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


class PeakMem:
    """Samples process RSS and MPS driver memory every 5 ms; records the peak."""

    def __init__(self, device):
        self.device, self.proc = device, psutil.Process()
        self.rss = self.gpu = 0
        self._stop = threading.Event()

    def _sample(self):
        self.rss = max(self.rss, self.proc.memory_info().rss)
        if self.device.type == "mps":
            self.gpu = max(self.gpu, torch.mps.driver_allocated_memory())

    def _run(self):
        while not self._stop.is_set():
            self._sample()
            time.sleep(0.005)

    def __enter__(self):
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        self._sample()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()
        self._sample()

    def as_dict(self):
        d = {"peak_rss_mb": round(self.rss / 2**20, 1)}
        if self.device.type == "mps":
            d["peak_mps_driver_mb"] = round(self.gpu / 2**20, 1)
        if self.device.type == "cuda":
            d["peak_cuda_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            d["gpu"] = torch.cuda.get_device_name()
        return d


def timed(device, fn):
    sync(device)
    with PeakMem(device) as mem:
        t0 = time.perf_counter()
        out = fn()
        sync(device)
        dt = time.perf_counter() - t0
    return out, round(dt, 3), mem.as_dict()


def hardware_info():
    def sh(cmd):
        try:
            return subprocess.check_output(cmd, text=True).strip()
        except Exception:
            return None

    def linux_cpu():
        try:
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            return None

    return {
        "cpu": sh(["sysctl", "-n", "machdep.cpu.brand_string"]) or linux_cpu() or platform.processor(),
        "cpu_cores": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mps_available": torch.backends.mps.is_available(),
        "cuda_available": torch.cuda.is_available(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = torch.device(args.device)
    out = Path(args.out or HERE / "results" / args.device)
    out.mkdir(parents=True, exist_ok=True)

    # Download / verify weights first so loading time excludes network.
    for name in ["transmitter", "text300M", "diffusion"]:
        load_config(name)
    from shap_e.models.download import MODEL_PATHS, fetch_file_cached
    for name in ["transmitter", "text300M"]:
        fetch_file_cached(MODEL_PATHS[name])

    def load():
        xm = load_model("transmitter", device=device)
        model = load_model("text300M", device=device)  # also loads CLIP ViT-L/14
        diffusion = diffusion_from_config(load_config("diffusion"))
        return xm, model, diffusion

    (xm, model, diffusion), load_s, load_mem = timed(device, load)
    print(f"load: {load_s}s {load_mem}")

    runs = []
    for slug, prompt, seed in PROMPTS:
        torch.manual_seed(seed)

        def infer():
            return sample_latents(
                batch_size=1, model=model, diffusion=diffusion,
                model_kwargs=dict(texts=[prompt]), progress=False, **SAMPLING,
            )

        latents, infer_s, infer_mem = timed(device, infer)
        ply = out / f"{slug}_seed{seed}.ply"

        def extract():
            mesh = decode_latent_mesh(xm, latents[0]).tri_mesh()
            with open(ply, "wb") as f:
                mesh.write_ply(f)
            return mesh

        mesh, mesh_s, mesh_mem = timed(device, extract)
        torch.save(latents.cpu(), out / f"{slug}_seed{seed}_latent.pt")
        r = {
            "prompt": prompt, "seed": seed, "ply": ply.name,
            "inference_s": infer_s, "inference_mem": infer_mem,
            "mesh_extraction_s": mesh_s, "mesh_mem": mesh_mem,
            "vertices": int(mesh.verts.shape[0]), "faces": int(mesh.faces.shape[0]),
            "latent_mean": float(latents.mean()), "latent_std": float(latents.std()),
        }
        print(r)
        runs.append(r)

    results = {
        "shap_e_commit": "50131012ee11c9d2617f3886c10f000d3c7a3b43",
        "hardware": hardware_info(),
        "device": args.device,
        "precision": "fp16 autocast (use_fp16=True), fp32 weights" if SAMPLING["use_fp16"] else "fp32",
        "models": {
            "text_encoder": "CLIP ViT-L/14 (inside text300M)",
            "diffusion_model": "text300M (text_cond.pt)",
            "decoder": "transmitter (transmitter.pt), STF mesh output",
            "configs": {n: load_config(n) for n in ["text300M", "diffusion"]},
        },
        "sampling": {**SAMPLING, "sampler": "karras heun", "batch_size": 1},
        "mesh": {"method": "decode_latent_mesh -> STF SDF, marching cubes, STF renderer default grid (rendered via 2x2 pan cameras)"},
        "load_s": load_s, "load_mem": load_mem,
        "peak_rss_process_mb": round(psutil.Process().memory_info().rss / 2**20, 1),
        "runs": runs,
        "note": "First prompt includes cold-start/warmup effects. Memory sampled every 5 ms.",
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"wrote {out / 'results.json'}")


if __name__ == "__main__":
    main()
