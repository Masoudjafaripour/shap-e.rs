//! Model configurations, read from `weights/configs.json` (copied verbatim from the
//! upstream YAML files by `scripts/convert_weights.py`). Only the fields the port
//! will use are typed; the transmitter config is kept as raw JSON for now.

use std::path::Path;

use anyhow::Result;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Configs {
    #[serde(rename = "text300M")]
    pub text300m: Text300MConfig,
    pub diffusion: DiffusionConfig,
    pub transmitter: serde_json::Value,
}

/// `SplitVectorDiffusion` wrapping a `CLIPImagePointDiffusionTransformer`.
#[derive(Debug, Clone, Deserialize)]
pub struct Text300MConfig {
    pub name: String,
    pub d_latent: usize,
    pub latent_ctx: usize,
    pub inner: TransformerConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TransformerConfig {
    pub name: String,
    pub width: usize,
    pub layers: usize,
    pub heads: usize,
    pub init_scale: f64,
    pub cond_drop_prob: f64,
    pub time_token_cond: bool,
    pub token_cond: bool,
    pub use_pos_emb: bool,
    pub pos_emb_init_scale: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DiffusionConfig {
    pub schedule: String,
    pub timesteps: usize,
    pub mean_type: String,
}

impl Configs {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
    }
}
