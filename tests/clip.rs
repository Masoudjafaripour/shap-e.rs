//! CLIP tokenizer, text encoder and Shap-E conditioning tests.
//!
//! `#[ignore]` tests need the generated files in ./weights:
//!   scripts/convert_weights.py, scripts/export_clip_tokenizer.py, scripts/clip_reference.py
//! Run with: cargo test --release --features cuda -- --include-ignored

use std::collections::HashMap;
use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use serde::Deserialize;
use shap_e::clip::text_cleaner::CleanError;
use shap_e::clip::{CONTEXT_LENGTH, ClipTextEncoder, ClipTokenizer};
use shap_e::conditioning::{ClipEmbedProjection, TextConditioner, with_guidance_batch};
use shap_e::reference::agreement;
use shap_e::weights::Checkpoint;

const PROMPTS: [&str; 3] = ["a shark", "a red wooden chair", "an airplane"];

fn weights() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("weights")
}

fn tokenizer() -> ClipTokenizer {
    ClipTokenizer::from_file(weights().join("clip_tokenizer.json")).expect("run scripts/export_clip_tokenizer.py")
}

// ------------------------------------------------------------- no weights needed

#[test]
fn guidance_batch_appends_zero_rows() {
    let e = Tensor::new(&[[1f32, 2.], [3., 4.]], &Device::Cpu).unwrap();
    let g = with_guidance_batch(&e).unwrap().to_vec2::<f32>().unwrap();
    assert_eq!(g, vec![vec![1., 2.], vec![3., 4.], vec![0., 0.], vec![0., 0.]]);
}

#[test]
fn clip_embed_projection_math() {
    // y = W (sqrt(D) x) + b
    let dev = Device::Cpu;
    let mut t = HashMap::new();
    t.insert("wrapped.clip_embed.weight".to_string(), Tensor::new(&[[1f32, 0., 0., 0.], [0., 1., 1., 0.]], &dev).unwrap());
    t.insert("wrapped.clip_embed.bias".to_string(), Tensor::new(&[0.5f32, -1.], &dev).unwrap());
    let ckpt = Checkpoint { name: "t".into(), tensors: t };
    let p = ClipEmbedProjection::new(&ckpt, 4, 2).unwrap();
    let x = Tensor::new(&[[0.5f32, 0.5, 0.5, 0.5]], &dev).unwrap();
    let y = p.forward(&x, DType::F32).unwrap().to_vec2::<f32>().unwrap();
    assert_eq!(y, vec![vec![1.5, 1.0]]); // sqrt(4)*0.5 = 1
}

// ------------------------------------------------------------- tokenizer parity

#[derive(Deserialize)]
struct CorpusRow {
    text: String,
    ids: Option<Vec<u32>>,
    row77: Option<Vec<u32>>,
    is_bad: bool,
}

#[test]
#[ignore = "needs ./weights"]
fn tokenizer_benchmark_prompts() {
    let tok = tokenizer();
    assert_eq!(tok.vocab_size(), 49408);
    assert_eq!((tok.sot, tok.eot), (49406, 49407));
    let rows = tok.tokenize(&PROMPTS).unwrap();
    assert_eq!(rows[0][..4], [49406, 320, 7980, 49407]);
    assert_eq!(rows[1][..6], [49406, 320, 736, 9057, 4269, 49407]);
    assert_eq!(rows[2][..4], [49406, 550, 16451, 49407]);
    assert!(rows.iter().all(|r| r.len() == CONTEXT_LENGTH));
    assert_eq!(tok.decode(&tok.encode("a red wooden chair").unwrap()), "a red wooden chair ");
}

#[test]
#[ignore = "needs ./weights"]
fn tokenizer_matches_openai_on_corpus() {
    let tok = tokenizer();
    // SHAP_E_TOKEN_CORPUS can point at a larger corpus in the same format.
    let path = std::env::var("SHAP_E_TOKEN_CORPUS").map(PathBuf::from).unwrap_or_else(|_| weights().join("clip_tokens.json"));
    let corpus: Vec<CorpusRow> = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let (mut exact, mut refused) = (0, vec![]);
    for row in &corpus {
        assert_eq!(tok.is_bad(&row.text), row.is_bad, "is_bad mismatch for {:?}", row.text);
        match tok.encode(&row.text) {
            Ok(ids) => {
                assert_eq!(Some(&ids), row.ids.as_ref(), "ids differ for {:?} (cleaned {:?})", row.text, tok.clean(&row.text));
                let r77 = tok.tokenize(&[row.text.as_str()]).unwrap()[0].to_vec();
                assert_eq!(Some(&r77), row.row77.as_ref(), "77-token row differs for {:?}", row.text);
                exact += 1;
            }
            Err(CleanError::NeedsMojibakeRepair(gate_text)) => {
                // Refusal must come from ftfy's own gate: the text reaching
                // fix_encoding (after HTML unescaping) is flagged by is_bad.
                assert!(tok.is_bad(&gate_text), "refused without is_bad: {:?}", row.text);
                refused.push(row.text.clone());
            }
        }
    }
    eprintln!("tokenizer parity: {exact}/{} exact, {} refused (ftfy mojibake repair)", corpus.len(), refused.len());
    assert!(exact >= corpus.len() - refused.len());
}

// ------------------------------------------------------------- encoder parity

fn conditioner(device: &Device, dtype: DType) -> TextConditioner {
    let clip_ckpt = Checkpoint::load("clip_text", weights().join("clip_text.safetensors"), device).unwrap();
    let text_cond =
        Checkpoint::load_subset("text_cond", weights().join("text_cond.safetensors"), &["wrapped.clip_embed."], device)
            .unwrap();
    let clip = ClipTextEncoder::new(&clip_ckpt, dtype).unwrap();
    let clip_embed = ClipEmbedProjection::new(&text_cond, 768, 1024).unwrap();
    TextConditioner { tokenizer: tokenizer(), clip, clip_embed }
}

/// (stage, max rel_l2, max 1-cos)
fn check_against(device: &Device, dtype: DType, reference: &str, limits: &[(&str, f64, f64)]) {
    let c = conditioner(device, dtype);
    let r = candle_core::safetensors::load(weights().join(format!("clip_reference_{reference}.safetensors")), &Device::Cpu)
        .unwrap();
    let tokens = c.tokens(&PROMPTS).unwrap();
    assert_eq!(
        tokens.to_device(&Device::Cpu).unwrap().to_vec2::<u32>().unwrap(),
        r["tokens"].to_dtype(DType::U32).unwrap().to_vec2::<u32>().unwrap()
    );
    let tr = c.clip.trace(&tokens).unwrap();
    let cond = c.cond_tokens(&tr.embedding, dtype).unwrap();
    let got: HashMap<&str, &Tensor> = [
        ("embed_in", &tr.embed_in),
        ("layer_11", &tr.layers[11]),
        ("ln_final", &tr.ln_final),
        ("pooled", &tr.pooled),
        ("projected", &tr.projected),
        ("embedding", &tr.embedding),
        ("cond_token", &cond),
    ]
    .into();
    for &(stage, rel, cos) in limits {
        let a = agreement(got[stage], &r[stage]).unwrap();
        assert!(a.rel_l2 <= rel && 1.0 - a.min_cos <= cos, "{stage}: {a:?} exceeds rel {rel}, 1-cos {cos}");
    }
    // unit-norm embeddings, 1024-wide conditioning token
    let norms = tr.embedding.sqr().unwrap().sum(1).unwrap().to_vec1::<f32>().unwrap();
    assert!(norms.iter().all(|n| (n - 1.0).abs() < 1e-5));
    assert_eq!(cond.dims(), &[3, 1024]);
}

#[test]
#[ignore = "needs ./weights"]
fn encoder_matches_pytorch_cpu_f32() {
    let lim = [
        ("embed_in", 0.0, 1e-12),
        ("layer_11", 1e-5, 1e-9),
        ("ln_final", 1e-5, 1e-9),
        ("embedding", 1e-5, 1e-9),
        ("cond_token", 1e-5, 1e-9),
    ];
    check_against(&Device::Cpu, DType::F32, "cpu", &lim);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs ./weights"]
fn encoder_matches_pytorch_cuda_f16() {
    // Upstream's CUDA path is fp16; limits sit just above PyTorch's own fp16-vs-fp32 gap.
    let lim = [
        ("embed_in", 0.0, 1e-12),
        ("layer_11", 1e-3, 1e-4),
        ("embedding", 3e-3, 1e-5),
        ("cond_token", 3e-3, 1e-5),
    ];
    check_against(&Device::new_cuda(0).unwrap(), DType::F16, "cuda", &lim);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs ./weights"]
fn encoder_cuda_f32_matches_pytorch_fp32() {
    let lim = [("embedding", 1e-5, 1e-9), ("cond_token", 1e-5, 1e-9)];
    check_against(&Device::new_cuda(0).unwrap(), DType::F32, "cpu", &lim);
}
