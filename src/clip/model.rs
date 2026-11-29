//! CLIP ViT-L/14 text encoder, as used by Shap-E's text-conditional model.
//!
//! The 12 transformer layers are Candle's own `ClipEncoder`
//! (`candle_transformers::models::clip::text_model`), which matches OpenAI's
//! architecture: pre-LayerNorm residual blocks, causal self-attention, QuickGELU
//! MLP, LayerNorm eps 1e-5. OpenAI's checkpoint names are mapped onto Candle's at
//! load time (no re-export needed).
//!
//! The parts around the encoder (token + position embedding, final LayerNorm,
//! EOT pooling and `text_projection`) are written out here because Candle's
//! `ClipTextTransformer` keeps its embedding private and has no projection, and
//! we need every intermediate for verification.
//!
//! Precision: in F16 mode the encoder's internal LayerNorms run in f16 with
//! f16-rounded parameters (Candle's `ClipEncoderLayer` builds them from the
//! VarBuilder dtype), whereas PyTorch runs them in f32. The final LayerNorm here
//! follows PyTorch exactly. Attention logits/softmax are f32 in both.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use candle_core::{D, DType, Device, Tensor};
use candle_nn::{LayerNorm, Module, VarBuilder};

use candle_transformers::models::clip::EncoderConfig;
use candle_transformers::models::clip::text_model::{Activation, ClipEncoder, ClipTextConfig};

use super::tokenizer::CONTEXT_LENGTH;
use crate::weights::Checkpoint;

/// Every intermediate of one forward pass (for verification against PyTorch).
pub struct TextEncoderTrace {
    /// token_embedding + positional_embedding, [B, 77, D]
    pub embed_in: Tensor,
    /// output of each residual block, [B, 77, D]
    pub layers: Vec<Tensor>,
    /// after ln_final, [B, 77, D]
    pub ln_final: Tensor,
    /// ln_final at the EOT position, [B, D]
    pub pooled: Tensor,
    /// pooled @ text_projection (= OpenAI `encode_text`), [B, P]
    pub projected: Tensor,
    /// projected in f32, L2-normalised (= Shap-E `embed_text`), [B, P]
    pub embedding: Tensor,
}

pub struct ClipTextEncoder {
    token_embedding: Tensor,
    positional_embedding: Tensor,
    encoder: ClipEncoder,
    ln_final: Fp32LayerNorm,
    text_projection: Tensor,
    causal_mask: Tensor,
    dtype: DType,
    pub config: ClipTextConfig,
}

/// Map OpenAI CLIP text-tower names onto Candle's (HF-style) encoder names.
/// `transformer.resblocks.{i}.attn.in_proj_*` is split into q/k/v (PyTorch's
/// `nn.MultiheadAttention` packs them in that order).
fn map_encoder_weights(ckpt: &Checkpoint, layers: usize, width: usize) -> Result<HashMap<String, Tensor>> {
    let mut m = HashMap::new();
    for i in 0..layers {
        let src = format!("transformer.resblocks.{i}");
        let dst = format!("encoder.layers.{i}");
        let w = ckpt.get(&format!("{src}.attn.in_proj_weight"), &[3 * width, width])?;
        let b = ckpt.get(&format!("{src}.attn.in_proj_bias"), &[3 * width])?;
        for (j, name) in ["q_proj", "k_proj", "v_proj"].iter().enumerate() {
            m.insert(format!("{dst}.self_attn.{name}.weight"), w.narrow(0, j * width, width)?.contiguous()?);
            m.insert(format!("{dst}.self_attn.{name}.bias"), b.narrow(0, j * width, width)?.contiguous()?);
        }
        for (s, d) in [
            ("attn.out_proj", "self_attn.out_proj"),
            ("ln_1", "layer_norm1"),
            ("ln_2", "layer_norm2"),
            ("mlp.c_fc", "mlp.fc1"),
            ("mlp.c_proj", "mlp.fc2"),
        ] {
            for p in ["weight", "bias"] {
                let t = ckpt.tensors.get(&format!("{src}.{s}.{p}")).with_context(|| format!("missing {src}.{s}.{p}"))?;
                m.insert(format!("{dst}.{d}.{p}"), t.clone());
            }
        }
    }
    Ok(m)
}

/// OpenAI's fp16-safe `LayerNorm`: computes in f32 with f32 parameters and casts
/// the result back to the input dtype.
struct Fp32LayerNorm(LayerNorm);

impl Fp32LayerNorm {
    fn new(ckpt: &Checkpoint, prefix: &str, width: usize) -> Result<Self> {
        let w = ckpt.get(&format!("{prefix}.weight"), &[width])?.to_dtype(DType::F32)?;
        let b = ckpt.get(&format!("{prefix}.bias"), &[width])?.to_dtype(DType::F32)?;
        Ok(Self(LayerNorm::new(w, b, 1e-5)))
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.0.forward(&x.to_dtype(DType::F32)?)?.to_dtype(x.dtype())?)
    }
}

impl ClipTextEncoder {
    /// Build from `clip_text.safetensors` (OpenAI names, stored dtypes).
    ///
    /// `dtype` is the compute dtype: F32 reproduces upstream on CPU, F16
    /// reproduces upstream on CUDA (where `clip.load` keeps the model in fp16).
    pub fn new(ckpt: &Checkpoint, dtype: DType) -> Result<Self> {
        let device = ckpt.tensors.values().next().context("empty checkpoint")?.device().clone();
        let tok = ckpt.tensors.get("token_embedding.weight").context("missing token_embedding.weight")?;
        let (vocab_size, width) = tok.dims2()?;
        let layers = (0..).take_while(|i| ckpt.tensors.contains_key(&format!("transformer.resblocks.{i}.ln_1.weight"))).count();
        let projection_dim = ckpt.tensors.get("text_projection").context("missing text_projection")?.dim(1)?;
        if width % 64 != 0 || layers == 0 {
            bail!("unexpected CLIP text tower: width {width}, {layers} layers");
        }
        let config = ClipTextConfig {
            vocab_size,
            embed_dim: width,
            activation: Activation::QuickGelu,
            intermediate_size: 4 * width,
            max_position_embeddings: CONTEXT_LENGTH,
            pad_with: None,
            num_hidden_layers: layers,
            num_attention_heads: width / 64, // OpenAI: transformer_heads = transformer_width // 64
            projection_dim,
        };
        let vb = VarBuilder::from_tensors(map_encoder_weights(ckpt, layers, width)?, dtype, &device);
        let encoder = ClipEncoder::new(vb.pp("encoder"), &EncoderConfig::Text(config.clone()))?;

        // OpenAI build_attention_mask: -inf strictly above the diagonal. Added to
        // f32 attention logits inside Candle's attention, whatever the model dtype.
        let mask: Vec<f32> = (0..CONTEXT_LENGTH)
            .flat_map(|i| (0..CONTEXT_LENGTH).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 }))
            .collect();
        let causal_mask = Tensor::from_vec(mask, (1, 1, CONTEXT_LENGTH, CONTEXT_LENGTH), &device)?;

        Ok(Self {
            token_embedding: tok.to_dtype(dtype)?,
            positional_embedding: ckpt.get("positional_embedding", &[CONTEXT_LENGTH, width])?.to_dtype(dtype)?,
            encoder,
            ln_final: Fp32LayerNorm::new(ckpt, "ln_final", width)?,
            text_projection: ckpt.get("text_projection", &[width, projection_dim])?.to_dtype(dtype)?,
            causal_mask,
            dtype,
            config,
        })
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn device(&self) -> &Device {
        self.token_embedding.device()
    }

    /// `tokens`: [B, 77] u32 from `ClipTokenizer::tokenize`.
    pub fn trace(&self, tokens: &Tensor) -> Result<TextEncoderTrace> {
        let (b, n) = tokens.dims2()?;
        if n != CONTEXT_LENGTH {
            bail!("expected {CONTEXT_LENGTH} tokens per row, got {n}");
        }
        let width = self.config.embed_dim;
        let x = self.token_embedding.index_select(&tokens.flatten_all()?, 0)?.reshape((b, n, width))?;
        let embed_in = x.broadcast_add(&self.positional_embedding)?;
        let mask = self.causal_mask.broadcast_as((b, 1, n, n))?;
        let layers = self.encoder.output_hidden_states(&embed_in, Some(&mask))?;
        let ln_final = self.ln_final.forward(layers.last().context("no layers")?)?;
        // EOT is the largest id in each row, so argmax finds its position.
        let eot_pos = tokens.argmax(D::Minus1)?.to_dtype(DType::U32)?; // [B]
        let idx = eot_pos.reshape((b, 1, 1))?.broadcast_as((b, 1, width))?.contiguous()?;
        let pooled = ln_final.gather(&idx, 1)?.squeeze(1)?;
        let projected = pooled.matmul(&self.text_projection)?;
        let p32 = projected.to_dtype(DType::F32)?;
        let embedding = p32.broadcast_div(&p32.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?)?;
        Ok(TextEncoderTrace { embed_in, layers, ln_final, pooled, projected, embedding })
    }

    /// Shap-E `ImageCLIP.embed_text`: L2-normalised `encode_text`, f32 [B, P].
    pub fn embed(&self, tokens: &Tensor) -> Result<Tensor> {
        Ok(self.trace(tokens)?.embedding)
    }
}
