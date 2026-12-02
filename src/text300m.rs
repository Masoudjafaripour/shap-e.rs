//! Shap-E `text300M` diffusion transformer (forward pass only).
//!
//! Upstream structure (`shap_e/models/generation/transformer.py`, `latent_diffusion.py`):
//!
//! ```text
//! SplitVectorDiffusion(n_ctx=1024, d_latent=1024*1024)
//!   x [B, 1048576] -> tokens [B, 1024, 1024]
//!   CLIPImagePointDiffusionTransformer(width=1024, layers=24, heads=16,
//!                                      token_cond=True, time_token_cond=True, use_pos_emb=True)
//!     h      = input_proj(tokens) + pos_emb                        # [B, 1024, 1024]
//!     t_tok  = time_embed(timestep_embedding(t, 1024))             # MLP 1024->4096->1024, GELU
//!     c_tok  = clip_embed(sqrt(768) * emb)                         # Linear 768->1024
//!     h      = ln_pre(cat([c_tok, t_tok, h], dim=1))               # [B, 1026, 1024]
//!     h      = 24 x { h += attn(ln_1(h)); h += mlp(ln_2(h)) }
//!     out    = output_proj(ln_post(h)[:, 2:])                      # [B, 1024, 2048]
//!   -> cat([eps.flatten(1), var.flatten(1)], dim=1)               # [B, 2097152]
//! ```
//!
//! Attention is upstream's `QKVMultiheadAttention`: `c_qkv` output is laid out per
//! head as `[q | k | v]` (64 channels each), q and k are both scaled by
//! `64^-1/4` before `q k^T`, softmax runs in f32, no mask.
//!
//! [`Precision::F16Autocast`] reproduces the dtype flow of `torch.autocast(fp16)`,
//! which is how `sample_latents(use_fp16=True)` runs the model: Linear layers and
//! the attention matmuls in f16 (f32 accumulation), LayerNorm / softmax / the
//! residual stream / token concatenation in f32.

use anyhow::{Context, Result, bail};
use candle_core::{D, DType, Device, Tensor};
use candle_nn::{LayerNorm, Linear, Module};

use crate::config::Text300MConfig;
use crate::weights::Checkpoint;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// Everything in f32 (PyTorch with autocast disabled).
    F32,
    /// torch.autocast(fp16) semantics (upstream default on CUDA).
    F16Autocast,
}

impl Precision {
    /// dtype of Linear / matmul inputs and outputs.
    pub fn compute(self) -> DType {
        match self {
            Precision::F32 => DType::F32,
            Precision::F16Autocast => DType::F16,
        }
    }
}

/// Opt-in speedups that change rounding slightly relative to PyTorch (all off =
/// upstream semantics). Both use only existing Candle ops.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FastPaths {
    /// Run softmax on the f16 attention logits with Candle's f16 kernel (exp in
    /// f16, f32 accumulation), instead of upstream's cast-to-f32 / softmax / cast-back.
    pub softmax_f16: bool,
    /// Fold the combined q.k scale (64^-1/2 = 2^-3, exact in any float format) into
    /// the q rows of `c_qkv` at load time instead of scaling q and k by 64^-1/4
    /// (which rounds) on every call.
    pub fold_qk_scale: bool,
    /// Fold the bias into the GEMM for Linear layers whose input is no wider than
    /// their output: `[x, 1, 0..] @ [W | b | 0..]^T` (K padded by 8 for tensor-core
    /// alignment). Replaces Candle's strided broadcast add with one input copy, and
    /// rounds once like PyTorch's fused addmm epilogue.
    pub fused_bias: bool,
}

impl FastPaths {
    pub fn all() -> Self {
        Self { softmax_f16: true, fold_qk_scale: true, fused_bias: true }
    }
}

/// A Linear layer, optionally with its bias folded into the weight matrix.
#[derive(Clone)]
enum Dense {
    Plain(Linear),
    /// weight [N, K + PAD]: columns K.. hold [b, 0, ..., 0]
    FusedBias { w_aug: Tensor, k: usize },
}

const BIAS_PAD: usize = 8;

impl Dense {
    fn new(l: Linear, fuse: bool) -> Result<Self> {
        if !fuse {
            return Ok(Dense::Plain(l));
        }
        let w = l.weight();
        let (n, k) = w.dims2()?;
        let b = l.bias().context("bias")?.reshape((n, 1))?;
        let pad = Tensor::zeros((n, BIAS_PAD - 1), w.dtype(), w.device())?;
        Ok(Dense::FusedBias { w_aug: Tensor::cat(&[w, &b, &pad], 1)?, k })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Dense::Plain(l) => Ok(l.forward(x)?),
            Dense::FusedBias { w_aug, k } => {
                let dims = x.dims().to_vec();
                let m: usize = dims[..dims.len() - 1].iter().product();
                let x2 = x.reshape((m, *k))?;
                let ones = Tensor::ones((m, 1), x.dtype(), x.device())?;
                let zeros = Tensor::zeros((m, BIAS_PAD - 1), x.dtype(), x.device())?;
                let xa = Tensor::cat(&[&x2, &ones, &zeros], 1)?;
                let y = xa.matmul(&w_aug.t()?)?;
                let mut out = dims;
                *out.last_mut().unwrap() = w_aug.dim(0)?;
                Ok(y.reshape(out)?)
            }
        }
    }

    fn to_device(&self, d: &Device) -> Result<Self> {
        Ok(match self {
            Dense::Plain(l) => Dense::Plain(Linear::new(l.weight().to_device(d)?, l.bias().map(|b| b.to_device(d)).transpose()?)),
            Dense::FusedBias { w_aug, k } => Dense::FusedBias { w_aug: w_aug.to_device(d)?, k: *k },
        })
    }
}

/// Named intermediates collected during a traced forward pass.
#[derive(Default)]
pub struct Trace(pub Vec<(String, Tensor)>);

impl Trace {
    fn push(t: &mut Option<&mut Trace>, name: &str, x: &Tensor) {
        if let Some(tr) = t.as_deref_mut() {
            tr.0.push((name.to_string(), x.clone()));
        }
    }

    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.0.iter().find(|(n, _)| n == name).map(|(_, t)| t)
    }
}

fn linear(ck: &Checkpoint, name: &str, in_dim: usize, out_dim: usize, dtype: DType) -> Result<Linear> {
    let w = ck.get(&format!("{name}.weight"), &[out_dim, in_dim])?.to_dtype(dtype)?;
    let b = ck.get(&format!("{name}.bias"), &[out_dim])?.to_dtype(dtype)?;
    Ok(Linear::new(w, Some(b)))
}

fn layer_norm(ck: &Checkpoint, name: &str, width: usize) -> Result<LayerNorm> {
    let w = ck.get(&format!("{name}.weight"), &[width])?.to_dtype(DType::F32)?;
    let b = ck.get(&format!("{name}.bias"), &[width])?.to_dtype(DType::F32)?;
    Ok(LayerNorm::new(w, b, 1e-5))
}

/// `MLP`: c_proj(gelu(c_fc(x))), exact (erf) GELU.
struct Mlp {
    c_fc: Dense,
    c_proj: Dense,
}

impl Mlp {
    /// `x` in the compute dtype; returns (after GELU, output), both in the compute dtype.
    fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let h = self.c_fc.forward(x)?.gelu_erf()?;
        let out = self.c_proj.forward(&h)?;
        Ok((h, out))
    }
}

struct Block {
    ln_1: LayerNorm,
    c_qkv: Dense,
    c_proj: Dense,
    ln_2: LayerNorm,
    mlp: Mlp,
}

pub struct Text300M {
    pub config: Text300MConfig,
    pub precision: Precision,
    pub fast: FastPaths,
    input_proj: Dense,
    pos_emb: Tensor,
    time_embed: Mlp,
    clip_embed: Dense,
    ln_pre: LayerNorm,
    blocks: Vec<Block>,
    ln_post: LayerNorm,
    output_proj: Dense,
    /// q and k are each multiplied by attn_ch^-1/4 (upstream: "more stable with f16").
    qk_scale: f64,
    clip_dim: usize,
    device: Device,
}

/// Multiply the q rows of a per-head `[q|k|v]` c_qkv layer by `s` (exact when s is a power of two).
fn scale_q_rows(l: &Linear, heads: usize, attn_ch: usize, s: f64) -> Result<Linear> {
    let n = l.weight().dim(0)?;
    let mut col = vec![1f32; n];
    for h in 0..heads {
        for c in 0..attn_ch {
            col[h * 3 * attn_ch + c] = s as f32;
        }
    }
    let dt = l.weight().dtype();
    let s = Tensor::from_vec(col, n, l.weight().device())?;
    let w = l.weight().to_dtype(DType::F32)?.broadcast_mul(&s.unsqueeze(1)?)?.to_dtype(dt)?;
    let b = l.bias().context("c_qkv bias")?.to_dtype(DType::F32)?.mul(&s)?.to_dtype(dt)?;
    Ok(Linear::new(w, Some(b)))
}

impl Text300M {
    /// Build from `text_cond.safetensors` (keys `wrapped.*`). Weights are cast once
    /// to the compute dtype (autocast casts them on every call; values are identical).
    pub fn new(ck: &Checkpoint, config: &Text300MConfig, precision: Precision) -> Result<Self> {
        Self::with_options(ck, config, precision, FastPaths::default(), None)
    }

    /// `device`: where to place the weights (default: the checkpoint's device).
    /// Loading the checkpoint on the CPU and passing a CUDA device casts on the host
    /// and uploads only the final (possibly f16) weights.
    pub fn with_options(
        ck: &Checkpoint,
        config: &Text300MConfig,
        precision: Precision,
        fast: FastPaths,
        device: Option<&Device>,
    ) -> Result<Self> {
        let device = match device {
            Some(d) => d.clone(),
            None => ck.tensors.values().next().context("empty checkpoint")?.device().clone(),
        };
        let w = config.inner.width;
        let heads = config.inner.heads;
        let n_ctx = config.latent_ctx;
        if !config.inner.token_cond || !config.inner.time_token_cond || !config.inner.use_pos_emb {
            bail!("only the text300M configuration (token_cond, time_token_cond, use_pos_emb) is supported");
        }
        if config.d_latent % n_ctx != 0 || w % heads != 0 {
            bail!("inconsistent config: d_latent {} n_ctx {n_ctx} width {w} heads {heads}", config.d_latent);
        }
        let in_ch = config.d_latent / n_ctx;
        let dt = precision.compute();
        let attn_ch = w / heads;
        let qk_scale = 1.0 / (attn_ch as f64).sqrt().sqrt();
        let clip_dim = ck.tensors.get("wrapped.clip_embed.weight").context("missing wrapped.clip_embed.weight")?.dim(1)?;

        // Linear layer -> Dense on the target device. The bias is fused into the
        // GEMM (fast path) only where the input is no wider than the output, where
        // copying the input is cheaper than a broadcast add on the output.
        let dense = |l: Linear| -> Result<Dense> {
            let (n, k) = l.weight().dims2()?;
            Dense::new(l, fast.fused_bias && k <= n)?.to_device(&device)
        };
        let ln = |name: &str| -> Result<LayerNorm> {
            let l = layer_norm(ck, name, w)?;
            Ok(LayerNorm::new(l.weight().to_device(&device)?, l.bias().context("ln bias")?.to_device(&device)?, 1e-5))
        };
        let mlp = |prefix: &str| -> Result<Mlp> {
            Ok(Mlp {
                c_fc: dense(linear(ck, &format!("{prefix}.c_fc"), w, 4 * w, dt)?)?,
                c_proj: dense(linear(ck, &format!("{prefix}.c_proj"), 4 * w, w, dt)?)?,
            })
        };
        let blocks = (0..config.inner.layers)
            .map(|i| {
                let p = format!("wrapped.backbone.resblocks.{i}");
                let mut qkv = linear(ck, &format!("{p}.attn.c_qkv"), w, 3 * w, dt)?;
                if fast.fold_qk_scale {
                    qkv = scale_q_rows(&qkv, heads, attn_ch, qk_scale * qk_scale)?;
                }
                Ok(Block {
                    ln_1: ln(&format!("{p}.ln_1"))?,
                    c_qkv: dense(qkv)?,
                    c_proj: dense(linear(ck, &format!("{p}.attn.c_proj"), w, w, dt)?)?,
                    ln_2: ln(&format!("{p}.ln_2"))?,
                    mlp: mlp(&format!("{p}.mlp"))?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            config: config.clone(),
            precision,
            fast,
            input_proj: dense(linear(ck, "wrapped.input_proj", in_ch, w, dt)?)?,
            pos_emb: ck.get("wrapped.pos_emb", &[n_ctx, w])?.to_dtype(DType::F32)?.to_device(&device)?,
            time_embed: mlp("wrapped.time_embed")?,
            clip_embed: dense(linear(ck, "wrapped.clip_embed", clip_dim, w, dt)?)?,
            ln_pre: ln("wrapped.ln_pre")?,
            blocks,
            ln_post: ln("wrapped.ln_post")?,
            output_proj: dense(linear(ck, "wrapped.output_proj", w, 2 * in_ch, dt)?)?,
            qk_scale,
            clip_dim,
            device,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Sinusoidal `timestep_embedding(t, dim)`: [cos(t f), sin(t f)], f_i = 10000^(-i/half). f32.
    pub fn timestep_embedding(&self, t: &Tensor, dim: usize) -> Result<Tensor> {
        let half = dim / 2;
        let freqs: Vec<f32> =
            (0..half).map(|i| (-(10000f64.ln() as f32) * i as f32 / half as f32).exp()).collect();
        let freqs = Tensor::from_vec(freqs, (1, half), &self.device)?;
        let args = t.to_dtype(DType::F32)?.unsqueeze(1)?.broadcast_mul(&freqs)?;
        let mut emb = Tensor::cat(&[args.cos()?, args.sin()?], 1)?;
        if dim % 2 == 1 {
            emb = Tensor::cat(&[&emb, &emb.narrow(1, 0, 1)?.zeros_like()?], 1)?;
        }
        Ok(emb)
    }

    /// Upstream `QKVMultiheadAttention`, `qkv` [B, T, 3*W] in the compute dtype.
    fn attention(&self, qkv: &Tensor) -> Result<Tensor> {
        let (b, t, w3) = qkv.dims3()?;
        let heads = self.config.inner.heads;
        let ch = w3 / heads / 3;
        let qkv = qkv.reshape((b, t, heads, 3 * ch))?;
        let split = |i: usize| -> Result<Tensor> { Ok(qkv.narrow(3, i * ch, ch)?.transpose(1, 2)?.contiguous()?) };
        let (q, k, v) = (split(0)?, split(1)?, split(2)?); // [B, H, T, ch]
        let (q, k) = if self.fast.fold_qk_scale {
            (q, k) // scale already folded into the q weights
        } else {
            ((q * self.qk_scale)?, (k * self.qk_scale)?) // "more stable with f16 than dividing afterwards"
        };
        let weight = q.matmul(&k.t()?)?; // [B, H, T, T]
        let wdtype = weight.dtype();
        let weight = if self.fast.softmax_f16 {
            candle_nn::ops::softmax_last_dim(&weight)?
        } else {
            candle_nn::ops::softmax_last_dim(&weight.to_dtype(DType::F32)?)?.to_dtype(wdtype)?
        };
        let out = weight.matmul(&v)?; // [B, H, T, ch]
        Ok(out.transpose(1, 2)?.reshape((b, t, heads * ch))?)
    }

    /// One forward pass. `x` [B, d_latent] (f32), `t` `[B]` timesteps, `emb` [B, 768]
    /// L2-normalised CLIP embeddings (zeros for the unconditional rows).
    /// Returns [B, 2*d_latent] = cat(eps, var) in f32.
    pub fn forward(&self, x: &Tensor, t: &Tensor, emb: &Tensor) -> Result<Tensor> {
        self.forward_traced(x, t, emb, None)
    }

    pub fn forward_traced(&self, x: &Tensor, t: &Tensor, emb: &Tensor, mut tr: Option<&mut Trace>) -> Result<Tensor> {
        let dt = self.precision.compute();
        let f32 = DType::F32;
        let w = self.config.inner.width;
        let n_ctx = self.config.latent_ctx;
        let b = x.dim(0)?;
        let in_ch = self.config.d_latent / n_ctx;

        // SplitVectorDiffusion + PointDiffusionTransformer permutes cancel out:
        // the token sequence is just x viewed as [B, n_ctx, in_ch].
        let tokens = x.reshape((b, n_ctx, in_ch))?.to_dtype(dt)?;
        let h = self.input_proj.forward(&tokens)?;
        Trace::push(&mut tr, "input_proj", &h);
        let h = h.to_dtype(f32)?.broadcast_add(&self.pos_emb)?; // f16 + f32 param -> f32
        Trace::push(&mut tr, "pos_added", &h);

        let te = self.timestep_embedding(t, w)?;
        let (_, t_tok) = self.time_embed.forward(&te.to_dtype(dt)?)?;
        Trace::push(&mut tr, "time_embed", &t_tok);
        let emb = emb.to_dtype(f32)?;
        anyhow::ensure!(emb.dims() == [b, self.clip_dim], "emb must be [{b}, {}]", self.clip_dim);
        let c_tok = self.clip_embed.forward(&(emb * (self.clip_dim as f64).sqrt())?.to_dtype(dt)?)?;
        Trace::push(&mut tr, "clip_embed", &c_tok);

        // cat([clip token, time token, h]) -- autocast promotes to the widest dtype (f32)
        let h = Tensor::cat(&[c_tok.to_dtype(f32)?.unsqueeze(1)?, t_tok.to_dtype(f32)?.unsqueeze(1)?, h], 1)?;
        let mut h = self.ln_pre.forward(&h)?;
        Trace::push(&mut tr, "ln_pre", &h);

        for (i, blk) in self.blocks.iter().enumerate() {
            let first = i == 0 && tr.is_some();
            let x1 = blk.ln_1.forward(&h)?;
            let qkv = blk.c_qkv.forward(&x1.to_dtype(dt)?)?;
            let a = self.attention(&qkv)?;
            let a_out = blk.c_proj.forward(&a)?;
            h = (h + a_out.to_dtype(f32)?)?;
            let x2 = blk.ln_2.forward(&h)?;
            let (fc, m_out) = blk.mlp.forward(&x2.to_dtype(dt)?)?;
            if first {
                // with a folded q scale, the q part of qkv is pre-scaled: not comparable to upstream
                let qkv_name = if self.fast.fold_qk_scale { "blk0_qkv_qscaled" } else { "blk0_qkv" };
                for (n, v) in [("blk0_ln_1", &x1), (qkv_name, &qkv), ("blk0_attn", &a), ("blk0_attn_out", &a_out),
                               ("blk0_after_attn", &h), ("blk0_ln_2", &x2), ("blk0_mlp_fc", &fc), ("blk0_mlp_out", &m_out)] {
                    Trace::push(&mut tr, n, v);
                }
            }
            h = (h + m_out.to_dtype(f32)?)?;
            Trace::push(&mut tr, &format!("block_{i:02}"), &h);
        }

        let h = self.ln_post.forward(&h)?;
        Trace::push(&mut tr, "ln_post", &h);
        let h = h.narrow(1, 2, n_ctx)?.to_dtype(dt)?; // drop the 2 condition tokens
        let out = self.output_proj.forward(&h)?; // [B, n_ctx, 2*in_ch]
        Trace::push(&mut tr, "output_proj", &out);
        let eps = out.narrow(D::Minus1, 0, in_ch)?.flatten_from(1)?;
        let var = out.narrow(D::Minus1, in_ch, in_ch)?.flatten_from(1)?;
        let out = Tensor::cat(&[eps, var], 1)?.to_dtype(f32)?;
        Trace::push(&mut tr, "output", &out);
        Ok(out)
    }
}
