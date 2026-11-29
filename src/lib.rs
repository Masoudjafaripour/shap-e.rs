//! Rust/Candle port of OpenAI Shap-E.
//!
//! Current scope: device selection, model configs, SafeTensors weight loading and
//! verification, and CLIP text conditioning. No diffusion or mesh decoding yet.

pub mod clip;
pub mod conditioning;
pub mod config;
pub mod device;
pub mod mem;
pub mod reference;
pub mod weights;
