//! CLIP text side: tokenizer (exact port of OpenAI's) and ViT-L/14 text encoder.

pub mod model;
pub mod text_cleaner;
pub mod tokenizer;
pub mod unicode;

pub use model::{ClipTextEncoder, TextEncoderTrace};
pub use tokenizer::{CONTEXT_LENGTH, ClipTokenizer};
