# shap-e.rs

A Rust/[Candle](https://github.com/huggingface/candle) port of OpenAI's
[Shap-E](https://github.com/openai/shap-e), measured against the upstream Python
implementation (pinned to commit `50131012`).

**Status:** the Python baseline is done. On the Rust side, weight loading and
verification work, and so does CLIP text conditioning (tokenizer, text encoder
and Shap-E's conditioning token). The diffusion transformer, sampler and mesh
extraction are not implemented yet.

## Layout

```
benchmarks/python/baseline.py    upstream Shap-E end-to-end benchmark (reference outputs)
benchmarks/python/load_bench.py  PyTorch weight-loading benchmark (for comparison)
benchmarks/python/clip_bench.py  PyTorch CLIP text-conditioning benchmark (for comparison)
scripts/convert_weights.py       one-time .pt -> .safetensors conversion + reference stats
scripts/export_clip_tokenizer.py one-time export of the tokenizer's data tables
scripts/clip_reference.py        PyTorch reference outputs for CLIP (testing only)
src/lib.rs                       library crate `shap_e`
  config.rs                      typed model configs (text300M, diffusion)
  device.rs                      cpu / cuda / cuda:N selection
  weights.rs                     SafeTensors checkpoint loading
  reference.rs                   verification and numerical agreement metrics
  mem.rs                         RSS / per-process GPU memory probes (Linux)
  clip/tokenizer.rs              OpenAI CLIP BPE tokenizer (port of SimpleTokenizer)
  clip/text_cleaner.rs           ftfy.fix_text + html.unescape + whitespace cleaning
  clip/unicode.rs                NFC and str.lower() pinned to Python's Unicode 14 data
  clip/model.rs                  CLIP ViT-L/14 text encoder (reuses Candle's ClipEncoder)
  conditioning.rs                prompt -> CLIP embedding -> Shap-E conditioning token
src/main.rs                      `shap-e-rs` CLI: smoke, inspect, verify, bench-load, tokenize, clip
tests/weights.rs                 weight-loading tests (synthetic + real checkpoints)
tests/clip.rs                    tokenizer / encoder / conditioning parity tests
```

## Requirements

- Rust (stable; tested with 1.100): `curl https://sh.rustup.rs -sSf | sh`
- For CUDA: an NVIDIA driver and the CUDA toolkit (`nvcc`). Tested with CUDA 12.0
  on an RTX 3090. Two settings in `.cargo/config.toml` are specific to this
  machine. `NVCC_CCBIN=/usr/bin/gcc-12` is needed because nvcc 12.0 rejects
  gcc 13. `CUDA_COMPUTE_CAP=86` matches the RTX 3090. Change both to suit your
  machine.
- The Python venv from `benchmarks/python` (set up as described in the baseline)
  plus `safetensors`. You need it only for the one-time conversion and for
  generating reference outputs. The Rust code never calls Python.

## 1. Convert the checkpoints (once)

Run `benchmarks/python/baseline.py` once so upstream downloads the weights into
`benchmarks/python/shap_e_model_cache/`. Then:

```bash
uv pip install --python benchmarks/python/.venv/bin/python safetensors
benchmarks/python/.venv/bin/python scripts/convert_weights.py
```

This writes `weights/` (about 3.2 GB, gitignored):

| file | contents | tensors | params | dtype |
|---|---|---|---|---|
| `text_cond.safetensors` | text300M diffusion transformer | 303 | 315.69M | f32 |
| `transmitter.safetensors` | transmitter (encoder + NeRSTF renderer) | 213 | 443.99M | f32 |
| `clip_text.safetensors` | CLIP ViT-L/14 text tower | 150 | 123.65M | f16 + f32 (as shipped) |
| `configs.json` | upstream model configs | | | |
| `reference.json` | per-tensor shape, dtype, sum, abs-sum and 8 sampled values | | | |

Tensors are copied byte for byte, keeping their PyTorch `state_dict` names.
Upstream ships CLIP as a TorchScript archive with mixed fp16/fp32 weights, which
is why it needs converting.

Then export the tokenizer data, and optionally generate the PyTorch references
used by the CLIP tests:

```bash
benchmarks/python/.venv/bin/python scripts/export_clip_tokenizer.py   # ~1 min -> weights/clip_tokenizer.json
benchmarks/python/.venv/bin/python scripts/clip_reference.py          # weights/clip_reference_{cpu,cuda}.safetensors,
                                                                      # weights/clip_tokens.json
```

## 2. Build and run

```bash
cargo build --release                    # CPU only
cargo build --release --features cuda    # with the CUDA backend

B=target/release/shap-e-rs
$B smoke      --device cuda      # basic tensor ops on the device vs CPU
$B inspect                       # names/shapes/dtypes/param counts + configs
$B verify     --device cuda      # loaded weights vs reference.json
$B bench-load --device cuda --only text_cond --repeats 3            # read and to_device timed separately
$B bench-load --device cuda --only text_cond --repeats 3 --direct   # mmap -> device, lower memory
$B tokenize "a red wooden chair"               # CLIP token ids
$B clip --device cuda                          # encode the 3 benchmark prompts, compare every stage
                                               # with PyTorch, report latency and memory
$B clip --device cuda --dtype f32              # same, in f32 (compared with the fp32 reference)
```

Add `--json` to `bench-load` or `clip` for machine-readable output. Run one
checkpoint per process with `--only` so peak-RSS numbers stay separate.

## CLIP text conditioning

The path being reproduced is upstream's `text300M`:

```text
tokens = clip.tokenize(prompts, truncate=True)       # [B, 77]
emb    = normalize(clip.encode_text(tokens))         # [B, 768] f32   (outside autocast)
emb    = cat([emb, zeros_like(emb)])                 # classifier-free guidance batch
token  = clip_embed(sqrt(768) * emb)                 # [2B, 1024]     (inside fp16 autocast)
```

**Precision:** upstream runs CLIP in **fp16 on CUDA** and in fp32 on CPU.
`FrozenImageCLIP` passes `dtype=None`, and `clip.load` only calls `.float()` on
CPU. `shap-e-rs clip --dtype auto` (the default) does the same.

**Tokenizer:** a native port of OpenAI's `SimpleTokenizer` and the text cleaning
it does first (`ftfy.fix_text`, `html.unescape` twice, whitespace collapse,
`lower`). To match exactly, it uses Python's own tables, exported by
`scripts/export_clip_tokenizer.py` and not taken from Rust's newer Unicode
data:
- the BPE merges, HTML5 entities and ftfy tables;
- per-character membership of the tokenizer regex's classes *as Python's
  `regex` module matches them under IGNORECASE*;
- NFC data and `str.lower()` mappings from Unicode 14.

The one part of ftfy that isn't ported is mojibake repair (`fix_encoding`, a
large heuristic). Its entry gate is ported. Text that ftfy's `is_bad` detector
flags returns `CleanError::NeedsMojibakeRepair` instead of possibly-wrong tokens.
Everything else matches exactly.

**Encoder:** the 12 transformer layers are Candle's own
`candle_transformers::models::clip::text_model::ClipEncoder`, which matches
OpenAI's architecture: pre-LN, causal attention, QuickGELU, LayerNorm eps 1e-5.
OpenAI's names are mapped onto Candle's at load time, and the packed
`attn.in_proj_*` is split into q/k/v. Candle has no ViT-L/14 text config, so it
is derived from the weight shapes (width 768, 12 layers, 12 heads). The
embeddings, final LayerNorm, EOT pooling and `text_projection` are written out
in `clip/model.rs`. Candle's `ClipTextTransformer` keeps its embedding private
and has no projection, and every intermediate is needed for verification. One
precision difference remains in f16 mode. Candle's encoder LayerNorms run in f16
with f16-rounded parameters, whereas PyTorch computes them in f32. Its effect is
within fp16 noise; see the results below.

## 3. Tests

```bash
cargo test --release                                     # synthetic tests
cargo test --release --features cuda -- --include-ignored  # + real weights / CLIP parity on CPU and CUDA
# a larger tokenizer corpus in the same JSON format can be supplied with:
SHAP_E_TOKEN_CORPUS=path/to/corpus.json cargo test --release --test clip tokenizer_matches -- --ignored
```

## Results so far (RTX 3090, i9-12900K, warm page cache)

**End-to-end Python baseline** (`benchmarks/python/results/cuda/results.json`):
load 25.2 s, inference about 7.4 s per prompt (64 Karras steps, fp16), mesh
extraction about 0.5 s, peak 4.8 GB on the GPU.

**Weight loading, file to CUDA** (median of 3,
`benchmarks/rust/results/load.json`):

| checkpoint | Rust direct | Rust peak RSS | PyTorch safetensors | PyTorch `.pt` | GPU (Rust process) |
|---|---|---|---|---|---|
| text_cond (1.2 GB) | 0.62 s | 1.41 GB | 0.17 s | 0.65 s | 1484 MiB |
| transmitter (1.7 GB) | 0.90 s | 1.90 GB | 0.24 s | 0.93 s | 1964 MiB |
| clip_text (0.3 GB) | 0.15 s | 0.52 GB | | | 588 MiB |

The GPU column is the whole process, including a CUDA context of about
268 MiB. Weights match the reference exactly: every sampled value is bit-exact,
sums agree to within 1e-13 relative error, and names, shapes, dtypes and
parameter counts all match, on both CPU and CUDA.

### CLIP text conditioning (3 benchmark prompts, batch of 3)

`benchmarks/rust/results/clip_*.json`; PyTorch numbers come from
`benchmarks/python/clip_bench.py`, which uses upstream `FrozenImageCLIP`.

**Agreement with PyTorch.** "Rust vs PyTorch" compares each Rust configuration
with PyTorch in the same precision. The last row shows how far PyTorch's own
fp16 CUDA output is from its fp32 output, which is the noise floor for fp16.

| | tokens | embed_in | layer 12 rel. L2 | final embedding rel. L2 | final embedding 1−cos | cond. token rel. L2 |
|---|---|---|---|---|---|---|
| CPU f32 vs PyTorch CPU fp32 | identical | identical | 4.2e-7 | 7.0e-7 | 3e-13 | 9.2e-7 |
| CUDA f32 vs PyTorch fp32 | identical | identical | 2.2e-7 | 4.5e-7 | 2e-13 | 5.9e-7 |
| CUDA f16 vs PyTorch CUDA fp16 | identical | identical | 2.8e-4 | 9.4e-4 | 5.9e-7 | 1.3e-3 |
| *PyTorch fp16 vs PyTorch fp32* | | | *9.3e-4* | *6.6e-4* | *2.7e-7* | *8.8e-4* |

Tokenizer parity: on the 445-string corpus in `clip_tokens.json` (prompts, edge
cases, HTML, Unicode, random strings), 440 match exactly. The other 5 are refused
by the mojibake gate. On a further 20,000 adversarial random strings, 16,966
match exactly, there are 0 mismatches, and 3,034 are refused by the mojibake
gate. On those refused strings, Python's `fix_encoding` really did rewrite most
of the flagged text (2,590 of 3,018).

**Latency** (warm median of 20; the first call includes kernel warm-up):

| | tokenize | encode | `clip_embed` | first encode |
|---|---|---|---|---|
| Rust CPU f32 | 0.09 ms | 198 ms | 0.6 ms | 235 ms |
| PyTorch CPU fp32 (tokenize + encode) | 0.33 ms | 72 ms | | 74 ms |
| Rust CUDA f16 | 0.04 ms | 4.9 ms | 0.05 ms | 62 ms |
| Rust CUDA f32 | 0.04 ms | 7.3 ms | 0.04 ms | 31 ms |
| PyTorch CUDA fp16 (tokenize + encode) | 0.20 ms | 3.2 ms | | 99 ms |

**Load and memory:**

| | load | peak RSS | GPU (process, nvidia-smi) |
|---|---|---|---|
| Rust CPU f32 | 0.40 s | 750 MiB | |
| Rust CUDA f16 | 0.18 s | 539 MiB | 602 MiB (of which 268 MiB is the CUDA context) |
| PyTorch CPU (`FrozenImageCLIP`) | 5.3 s | 4337 MiB | |
| PyTorch CUDA (`FrozenImageCLIP`) | 5.3 s | 4423 MiB | 1248 MiB (908 MiB allocated) |

Rust loads only the CLIP text tower and the 3 MB `clip_embed` slice of
text_cond. Upstream loads the whole CLIP model, vision tower included, so the
memory comparison partly reflects what each side loads, not just efficiency.
