//! Shap-E text conditioning: prompt -> CLIP embedding -> conditioning token.
//!
//! Mirrors upstream (`CLIPImagePointDiffusionTransformer` + `sample_latents`):
//!
//! ```text
//! emb   = embed_text(prompts)              # [B, 768] f32, L2-normalised      (outside autocast)
//! emb   = cat([emb, zeros_like(emb)])      # classifier-free guidance batch  (guidance_scale != 1)
//! token = clip_embed(sqrt(768) * emb)      # Linear 768 -> 1024              (inside fp16 autocast)
//! ```
//!
//! The token is later prepended to the diffusion transformer's input sequence.

use anyhow::Result;
use candle_core::{DType, Tensor};

use crate::clip::{ClipTextEncoder, ClipTokenizer};
use crate::weights::Checkpoint;

/// `wrapped.clip_embed` from text_cond: Linear(768 -> 1024).
pub struct ClipEmbedProjection {
    weight: Tensor,
    bias: Tensor,
}

impl ClipEmbedProjection {
    pub fn new(text_cond: &Checkpoint, clip_dim: usize, width: usize) -> Result<Self> {
        Ok(Self {
            weight: text_cond.get("wrapped.clip_embed.weight", &[width, clip_dim])?.clone(),
            bias: text_cond.get("wrapped.clip_embed.bias", &[width])?.clone(),
        })
    }

    /// `clip_embed(sqrt(D) * emb)` computed in `dtype` (F16 = torch fp16 autocast:
    /// input, weight and bias cast to f16), returned as f32 [B, width].
    pub fn forward(&self, emb: &Tensor, dtype: DType) -> Result<Tensor> {
        let d = emb.dim(1)? as f64;
        let x = (emb.to_dtype(DType::F32)? * d.sqrt())?.to_dtype(dtype)?;
        let w = self.weight.to_dtype(dtype)?;
        let b = self.bias.to_dtype(dtype)?;
        Ok(x.matmul(&w.t()?)?.broadcast_add(&b)?.to_dtype(DType::F32)?)
    }
}

/// Append the all-zero unconditional embeddings used for classifier-free guidance.
pub fn with_guidance_batch(emb: &Tensor) -> Result<Tensor> {
    Ok(Tensor::cat(&[emb, &emb.zeros_like()?], 0)?)
}

/// Tokenizer + CLIP text encoder + Shap-E `clip_embed`.
pub struct TextConditioner {
    pub tokenizer: ClipTokenizer,
    pub clip: ClipTextEncoder,
    pub clip_embed: ClipEmbedProjection,
}

impl TextConditioner {
    /// Token ids [B, 77] u32 on the encoder's device.
    pub fn tokens(&self, prompts: &[&str]) -> Result<Tensor> {
        let rows = self.tokenizer.tokenize(prompts)?;
        let flat: Vec<u32> = rows.iter().flatten().copied().collect();
        Ok(Tensor::from_vec(flat, (rows.len(), crate::clip::CONTEXT_LENGTH), self.clip.device())?)
    }

    /// Shap-E's cached `embeddings` model kwarg: [B, 768] f32, unit norm.
    pub fn embed(&self, prompts: &[&str]) -> Result<Tensor> {
        self.clip.embed(&self.tokens(prompts)?)
    }

    /// Conditioning tokens [B, 1024] f32; `dtype` is the diffusion model's compute dtype.
    pub fn cond_tokens(&self, emb: &Tensor, dtype: DType) -> Result<Tensor> {
        self.clip_embed.forward(emb, dtype)
    }
}
