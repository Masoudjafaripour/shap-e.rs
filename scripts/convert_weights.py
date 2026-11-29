"""One-time conversion of the original Shap-E checkpoints to SafeTensors.

Reads the checkpoints that upstream Shap-E downloads (unmodified) and writes:

  weights/text_cond.safetensors    text300M diffusion transformer (fp32, as stored)
  weights/transmitter.safetensors  transmitter encoder + renderer (fp32, as stored)
  weights/clip_text.safetensors    CLIP ViT-L/14 *text* tower only, original dtypes
                                   (mixed fp16/fp32; Shap-E casts to fp32 at runtime)
  weights/configs.json             model configs (copied from upstream YAMLs)
  weights/reference.json           per-tensor reference stats for the Rust verifier

Tensors are written byte-for-byte; no renaming, transposing or dtype changes, so
names match the PyTorch state_dict keys exactly.

Usage (from repo root, using the baseline venv):
  benchmarks/python/.venv/bin/python scripts/convert_weights.py \
      --cache benchmarks/python/shap_e_model_cache --out weights
"""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file

# Deterministic flat indices sampled for value checks (clamped to numel).
N_SAMPLES = 8


def sample_indices(numel: int) -> list[int]:
    if numel <= N_SAMPLES:
        return list(range(numel))
    # first, last, and evenly spaced interior positions
    return sorted({0, numel - 1, *[(i * numel) // (N_SAMPLES - 1) for i in range(1, N_SAMPLES - 1)]})


def tensor_ref(t: torch.Tensor) -> dict:
    flat = t.detach().reshape(-1)
    idx = sample_indices(flat.numel())
    f64 = flat.to(torch.float64)
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype).removeprefix("torch."),
        "numel": flat.numel(),
        "sum": f64.sum().item(),
        "abs_sum": f64.abs().sum().item(),
        "sample_idx": idx,
        "sample_val": [f64[i].item() for i in idx],
    }


def load_clip_text(path: Path) -> dict[str, torch.Tensor]:
    # OpenAI ships ViT-L-14.pt as TorchScript; read its state_dict and keep the
    # text tower (what Shap-E's text-conditional model uses).
    sd = torch.jit.load(str(path), map_location="cpu").state_dict()
    keep = {}
    for k, v in sd.items():
        if k.startswith("visual.") or k in ("input_resolution", "context_length", "vocab_size"):
            continue
        keep[k] = v
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("benchmarks/python/shap_e_model_cache"))
    ap.add_argument("--out", type=Path, default=Path("weights"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sources = {
        "text_cond": lambda: torch.load(args.cache / "text_cond.pt", map_location="cpu", weights_only=True),
        "transmitter": lambda: torch.load(args.cache / "transmitter.pt", map_location="cpu", weights_only=True),
        "clip_text": lambda: load_clip_text(args.cache / "ViT-L-14.pt"),
    }

    reference = {}
    for name, load in sources.items():
        t0 = time.perf_counter()
        sd = {k: v.contiguous() for k, v in load().items()}
        t_load = time.perf_counter() - t0
        out = args.out / f"{name}.safetensors"
        t0 = time.perf_counter()
        save_file(sd, str(out), metadata={"source": name, "format": "pt"})
        t_save = time.perf_counter() - t0
        n_params = sum(v.numel() for v in sd.values())
        reference[name] = {
            "file": out.name,
            "n_tensors": len(sd),
            "n_params": n_params,
            "tensors": {k: tensor_ref(v) for k, v in sd.items()},
        }
        print(f"{name}: {len(sd)} tensors, {n_params/1e6:.2f}M params, "
              f"torch load {t_load:.2f}s, save {t_save:.2f}s -> {out} ({out.stat().st_size/2**20:.0f} MiB)")

    configs = {
        "text300M": yaml.safe_load((args.cache / "text_cond_config.yaml").read_text()),
        "diffusion": yaml.safe_load((args.cache / "diffusion_config.yaml").read_text()),
        "transmitter": yaml.safe_load((args.cache / "transmitter_config.yaml").read_text()),
    }
    (args.out / "configs.json").write_text(json.dumps(configs, indent=2))
    (args.out / "reference.json").write_text(json.dumps(reference))
    print(f"wrote {args.out/'configs.json'} and {args.out/'reference.json'}")


if __name__ == "__main__":
    main()
