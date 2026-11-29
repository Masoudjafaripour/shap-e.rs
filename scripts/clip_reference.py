"""Reference outputs for the Rust CLIP text encoder and Shap-E conditioning (testing only).

Loads upstream text300M exactly as Shap-E does (`load_model("text300M")`, which builds
FrozenImageCLIP -> clip.load("ViT-L/14", jit=False)) and records, for the benchmark
prompts:

  tokens [N,77] i64          clip.tokenize(prompts, truncate=True)
  embed_in [N,77,768]        token_embedding + positional_embedding (model dtype)
  layer_00..layer_11         output of each transformer resblock (NLD)
  ln_final [N,77,768]        after ln_final
  pooled [N,768]             ln_final at the EOT position
  projected [N,768]          pooled @ text_projection  (unnormalised encode_text output)
  embedding [N,768]          model.cached_model_kwargs(...)["embeddings"]  (L2-normalised, f32)
  cond_token [N,1024]        wrapped.clip_embed(sqrt(768) * embedding)  (fp16 autocast on CUDA,
                             as inside sample_latents; fp32 on CPU)

All tensors are stored as float32 (fp16 -> fp32 is exact). On CUDA upstream keeps
CLIP in fp16 (FrozenImageCLIP passes dtype=None and clip.load only calls .float()
on CPU); on CPU it runs in fp32. Both are recorded.

Also writes weights/clip_tokens.json: a tokenizer parity corpus (raw BPE ids,
truncated 77-token rows, and ftfy's is_bad flag per string).

Usage: benchmarks/python/.venv/bin/python scripts/clip_reference.py --devices cpu cuda
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import clip
import ftfy.badness
import torch
from safetensors.torch import save_file
from shap_e.models.download import load_model

PROMPTS = ["a shark", "a red wooden chair", "an airplane"]  # benchmarks/python/baseline.py
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "benchmarks/python/shap_e_model_cache"


def corpus() -> list[str]:
    fixed = [
        *PROMPTS,
        "", " ", "A Shark!!", "a  red\twooden\nchair ", "It's a dog's life, isn't it? We'll see; they'd've.",
        "3.14159 and 1,000,000 apples", "user@example.com https://x.y/z?q=1&r=2", "C++ / C# / F#",
        "<|startoftext|>hello<|endoftext|>", "a <b>bold</b> &amp; brave move", "&amp;amp;lt;", "&lt;tag&gt; &copy &notit; &#39;x&#x27; &#0; &#128; &#x110000;",
        "fish &amp chips", "&AMP; &EACUTE; &Eacute;", "café café naïve résumé", "Ångström Å",
        "ﬁsh ﬂag Ĳsselmeer", "ＡＢＣ１２３　full width", "“curly” ‘quotes’ „quote‟",
        "line\r\nbreaks\rmixed and para\x85", "ctrl\x00chars\x07here\x1b[31mred\x1b[0m\x7f", "zero​width‍joiner﻿bom",
        "一只鲨鱼", "サメの椅子", "상어", "أسماك القرش",
        "ΑΚΡΟΣ ΣΣ", "İstanbul ı", "Straße ẞ", "\U0001f988 \U0001f680\U0001f3fd \U0001f468‍\U0001f469‍\U0001f467",
        "①② ½ ⅓ ² ٣٤", "ⒶⒷ ͅ ſt K", "tab nbsp em narrow",
        "\x1c\x1dsep\x1e\x1f", "a" * 300, "word " * 100, "supercalifragilisticexpialidocious antidisestablishmentarianism",
        "sÃ³ voilÃ le travail", "Ã©tÃ©", "â\u0080\u009c mojibake â\u0080\u009d", "the Mona Lisa™ ® ©",
        "\x80\x91\x92\x93\x94 c1 controls",
    ]
    rng = random.Random(0)
    pools = [
        "abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789", " \t\n", ".,;:!?'\"()[]{}-_/\\@#$%^&*+=<>|~`",
        "àáâäçèéêëîïñöüßøå",
        "一二三猫狗鱼山水", "あいうアイウ", "абвгдЖЯ",
        "αβγΣς", "\U0001f600\U0001f988\U0001f680❤️", "“”‘’…–—",
        "Ａａ０ﬁ", "́̈​ ",
    ]
    words = ["a", "the", "red", "wooden", "chair", "shark", "airplane", "lamp", "low-poly", "3d", "model", "of", "an", "tiny", "giant"]
    gen = []
    for _ in range(400):
        parts = []
        for _ in range(rng.randint(1, 12)):
            if rng.random() < 0.5:
                parts.append(rng.choice(words))
            else:
                pool = rng.choice(pools)
                parts.append("".join(rng.choice(pool) for _ in range(rng.randint(1, 6))))
        gen.append(rng.choice([" ", "", "  "]).join(parts))
    return fixed + gen


def tokenizer_corpus(path: Path):
    tok = clip.simple_tokenizer.SimpleTokenizer()
    rows = []
    for s in corpus():
        try:
            ids = tok.encode(s)
            row = clip.tokenize([s], truncate=True)[0].tolist()
            err = None
        except Exception as e:  # noqa: BLE001
            ids, row, err = None, None, repr(e)
        rows.append({"text": s, "ids": ids, "row77": row, "is_bad": ftfy.badness.is_bad(s), "error": err})
    path.write_text(json.dumps(rows, ensure_ascii=False))
    n_bad = sum(r["is_bad"] for r in rows)
    print(f"wrote {path}: {len(rows)} strings ({n_bad} flagged by ftfy is_bad)")


@torch.no_grad()
def reference(device: str, out: Path):
    dev = torch.device(device)
    t0 = time.perf_counter()
    model = load_model("text300M", device=dev, cache_dir=str(CACHE))
    t_load = time.perf_counter() - t0
    wrapped = model.wrapped
    cm = wrapped.clip.model.clip_model
    dtype = cm.dtype
    print(f"[{device}] clip dtype {dtype}, text300M load {t_load:.1f}s")

    tokens = clip.tokenize(PROMPTS, truncate=True).to(dev)
    acts = {}
    hooks = [
        blk.register_forward_hook(lambda m, i, o, k=f"layer_{n:02d}": acts.__setitem__(k, o.permute(1, 0, 2)))
        for n, blk in enumerate(cm.transformer.resblocks)
    ]
    hooks.append(cm.ln_final.register_forward_hook(lambda m, i, o: acts.__setitem__("ln_final", o)))

    # Official path used by sample_latents (outside autocast).
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    emb = model.cached_model_kwargs(len(PROMPTS), dict(texts=PROMPTS))["embeddings"]
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_embed = time.perf_counter() - t0
    for h in hooks:
        h.remove()

    embed_in = cm.token_embedding(tokens).type(dtype) + cm.positional_embedding.type(dtype)
    ln = acts["ln_final"].type(dtype)
    pooled = ln[torch.arange(len(PROMPTS)), tokens.argmax(dim=-1)]
    projected = pooled @ cm.text_projection
    check = projected.float() / torch.linalg.norm(projected.float(), dim=-1, keepdim=True)
    assert torch.equal(check, emb), "manual pooling/projection does not reproduce encode_text"

    with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
        cond = wrapped.clip_embed(math.sqrt(emb.shape[1]) * emb)

    # Timing: repeated embed of the three prompts (warm).
    times = []
    for _ in range(10):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.cached_model_kwargs(len(PROMPTS), dict(texts=PROMPTS))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    tensors = {"tokens": tokens.cpu(), "embed_in": embed_in, **{k: v for k, v in acts.items() if k.startswith("layer_")},
               "ln_final": ln, "pooled": pooled, "projected": projected, "embedding": emb, "cond_token": cond}
    tensors = {k: (v.cpu().float().contiguous() if v.is_floating_point() else v.cpu().contiguous()) for k, v in tensors.items()}
    meta = {"device": device, "clip_dtype": str(dtype), "prompts": json.dumps(PROMPTS),
            "first_embed_s": f"{t_embed:.5f}", "warm_embed_s_median": f"{sorted(times)[len(times)//2]:.5f}",
            "cuda_max_alloc_mib": f"{torch.cuda.max_memory_allocated()/2**20:.0f}" if dev.type == "cuda" else ""}
    path = out / f"clip_reference_{device}.safetensors"
    save_file(tensors, str(path), metadata=meta)
    print(f"[{device}] wrote {path}  first embed {t_embed*1e3:.1f} ms, warm median {float(meta['warm_embed_s_median'])*1e3:.1f} ms")


def main():
    # Upstream's default cache dir is $CWD/shap_e_model_cache (and clip.load ignores
    # cache_dir), so run from benchmarks/python to reuse the baseline's downloads.
    os.chdir(CACHE.parent)
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", nargs="+", default=["cpu", "cuda"])
    ap.add_argument("--out", type=Path, default=ROOT / "weights")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tokenizer_corpus(a.out / "clip_tokens.json")
    for d in a.devices:
        reference(d, a.out)


if __name__ == "__main__":
    main()
