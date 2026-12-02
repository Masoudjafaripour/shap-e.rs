//! Rust/Candle port of OpenAI Shap-E.
//!
//! Current scope: device selection, model configs, SafeTensors weight loading and
//! verification, CLIP text conditioning, and the text300M diffusion transformer
//! forward pass. No sampling loop or mesh decoding yet.

pub mod clip;
pub mod conditioning;
pub mod config;
pub mod device;
pub mod mem;
pub mod reference;
pub mod text300m;
pub mod weights;
