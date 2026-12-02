"""PyTorch reference for the text300M diffusion transformer forward pass (testing only).

Loads upstream `load_model("text300M")` and records, for fixed inputs:

  inputs:  x [B, 1048576], t [B] (integer timesteps, as GaussianToKarrasDenoiser passes),
           emb [B, 768] (CLIP embedding of "a shark" for row 0, zeros for row 1 = the
           classifier-free-guidance batch that sample_latents builds)
  stages:  input_proj, pos_added, time_embed, clip_embed, ln_pre,
           block_00..block_23 (output of each residual block),
           blk0_ln_1, blk0_qkv, blk0_attn (QKV attention output, before c_proj),
           blk0_attn_out (after c_proj), blk0_after_attn, blk0_ln_2, blk0_mlp_fc (after GELU),
           blk0_mlp_out, ln_post, output_proj, output [B, 2097152]

for two precisions: "f32" (autocast off) and "f16" (torch.autocast fp16, as inside
sample_latents with use_fp16=True). Everything is stored as float32; metadata records
each stage's original dtype.

Usage (run from anywhere):
  benchmarks/python/.venv/bin/python scripts/text300m_reference.py
"""

import argparse
import json
import math
import os
from pathlib import Path

import torch
from safetensors.torch import save_file
from shap_e.models.download import load_model

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "benchmarks/python/shap_e_model_cache"


def inputs(model, device):
    g = torch.Generator().manual_seed(0)
    sigma = 10.0  # a mid-schedule noise level (karras sigma range is 1e-3 .. 160)
    c_in = 1.0 / math.sqrt(sigma**2 + 1)
    x = torch.randn(2, model.d_latent, generator=g) * sigma * c_in
    t = torch.tensor([512, 37], dtype=torch.long)  # distinct per row to exercise the time embedding
    emb = model.cached_model_kwargs(1, dict(texts=["a shark"]))["embeddings"].cpu()
    emb = torch.cat([emb, torch.zeros_like(emb)])
    return x.to(device), t.to(device), emb.to(device)


@torch.no_grad()
def record(model, x, t, emb, autocast: bool):
    w = model.wrapped
    acts, dtypes = {}, {}

    def keep(name):
        def hook(_m, _i, o):
            acts[name] = o
        return hook

    hooks = [
        w.input_proj.register_forward_hook(keep("input_proj")),
        w.time_embed.register_forward_hook(keep("time_embed")),
        w.clip_embed.register_forward_hook(keep("clip_embed")),
        w.ln_pre.register_forward_hook(keep("ln_pre")),
        w.ln_post.register_forward_hook(keep("ln_post")),
        w.output_proj.register_forward_hook(keep("output_proj")),
    ]
    for i, blk in enumerate(w.backbone.resblocks):
        hooks.append(blk.register_forward_hook(keep(f"block_{i:02d}")))
    b0 = w.backbone.resblocks[0]
    hooks += [
        b0.ln_1.register_forward_hook(keep("blk0_ln_1")),
        b0.attn.c_qkv.register_forward_hook(keep("blk0_qkv")),
        b0.attn.attention.register_forward_hook(keep("blk0_attn")),
        b0.attn.register_forward_hook(keep("blk0_attn_out")),
        b0.ln_2.register_forward_hook(keep("blk0_ln_2")),
        b0.mlp.gelu.register_forward_hook(keep("blk0_mlp_fc")),
        b0.mlp.register_forward_hook(keep("blk0_mlp_out")),
    ]
    with torch.autocast("cuda", enabled=autocast):
        out = model(x, t, embeddings=emb)
    for h in hooks:
        h.remove()

    # derived stages
    with torch.autocast("cuda", enabled=autocast):
        acts["pos_added"] = acts["input_proj"] + w.pos_emb
        # residual after attention in block 0 (input to block 0 is ln_pre output)
        acts["blk0_after_attn"] = acts["ln_pre"] + acts["blk0_attn_out"]
    acts["output"] = out
    for k, v in acts.items():
        dtypes[k] = str(v.dtype).removeprefix("torch.")
    return {k: v.float().cpu().contiguous() for k, v in acts.items()}, dtypes


def main():
    os.chdir(CACHE.parent)  # upstream's cache dir is $CWD/shap_e_model_cache
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "weights")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False  # PyTorch default; stated for clarity
    dev = torch.device("cuda")
    model = load_model("text300M", device=dev)
    x, t, emb = inputs(model, dev)
    base = {"x": x.cpu().contiguous(), "t": t.cpu().float(), "emb": emb.cpu().contiguous()}
    for prec, autocast in [("f32", False), ("f16", True)]:
        acts, dtypes = record(model, x, t, emb, autocast)
        path = a.out / f"text300m_reference_{prec}.safetensors"
        save_file({**base, **acts}, str(path), metadata={"precision": prec, "dtypes": json.dumps(dtypes)})
        print(f"wrote {path}: {len(acts)} stages; output dtype {dtypes['output']}, "
              f"ln_pre {dtypes['ln_pre']}, block_00 {dtypes['block_00']}, blk0_qkv {dtypes['blk0_qkv']}, "
              f"blk0_mlp_fc {dtypes['blk0_mlp_fc']}")


if __name__ == "__main__":
    main()
