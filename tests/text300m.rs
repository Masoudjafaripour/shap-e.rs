//! text300M diffusion transformer tests.
//!
//! Synthetic tests (always run) compare a tiny random model against an independent
//! naive f64 implementation of upstream's math written below. `#[ignore]` tests
//! need ./weights (scripts/convert_weights.py, scripts/text300m_reference.py):
//!   cargo test --release --features cuda --test text300m -- --include-ignored

use std::collections::HashMap;
use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use shap_e::config::{Configs, Text300MConfig, TransformerConfig};
use shap_e::reference::agreement;
use shap_e::text300m::{FastPaths, Precision, Text300M, Trace};
use shap_e::weights::Checkpoint;

// ------------------------------------------------------------------ tiny model

const W: usize = 32;
const HEADS: usize = 2;
const LAYERS: usize = 2;
const N_CTX: usize = 8;
const IN_CH: usize = 4;
const CLIP: usize = 12;

fn tiny_config() -> Text300MConfig {
    Text300MConfig {
        name: "SplitVectorDiffusion".into(),
        d_latent: N_CTX * IN_CH,
        latent_ctx: N_CTX,
        inner: TransformerConfig {
            name: "CLIPImagePointDiffusionTransformer".into(),
            width: W,
            layers: LAYERS,
            heads: HEADS,
            init_scale: 0.25,
            cond_drop_prob: 0.1,
            time_token_cond: true,
            token_cond: true,
            use_pos_emb: true,
            pos_emb_init_scale: 0.05,
        },
    }
}

fn tiny_checkpoint() -> Checkpoint {
    let dev = Device::Cpu;
    let mut t: HashMap<String, Tensor> = HashMap::new();
    let mut seed = 0u64;
    let mut add = |name: &str, shape: &[usize], scale: f32, offset: f32| {
        // deterministic pseudo-random values (no RNG state shared with Candle)
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                offset + scale * (((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5)
            })
            .collect();
        t.insert(name.to_string(), Tensor::from_vec(v, shape, &dev).unwrap());
    };
    let lin = |add: &mut dyn FnMut(&str, &[usize], f32, f32), p: &str, i: usize, o: usize| {
        add(&format!("{p}.weight"), &[o, i], 2.0 / (i as f32).sqrt(), 0.0);
        add(&format!("{p}.bias"), &[o], 0.2, 0.0);
    };
    let ln = |add: &mut dyn FnMut(&str, &[usize], f32, f32), p: &str| {
        add(&format!("{p}.weight"), &[W], 0.4, 1.0);
        add(&format!("{p}.bias"), &[W], 0.2, 0.0);
    };
    lin(&mut add, "wrapped.input_proj", IN_CH, W);
    add("wrapped.pos_emb", &[N_CTX, W], 0.5, 0.0);
    lin(&mut add, "wrapped.time_embed.c_fc", W, 4 * W);
    lin(&mut add, "wrapped.time_embed.c_proj", 4 * W, W);
    lin(&mut add, "wrapped.clip_embed", CLIP, W);
    ln(&mut add, "wrapped.ln_pre");
    for l in 0..LAYERS {
        let p = format!("wrapped.backbone.resblocks.{l}");
        ln(&mut add, &format!("{p}.ln_1"));
        lin(&mut add, &format!("{p}.attn.c_qkv"), W, 3 * W);
        lin(&mut add, &format!("{p}.attn.c_proj"), W, W);
        ln(&mut add, &format!("{p}.ln_2"));
        lin(&mut add, &format!("{p}.mlp.c_fc"), W, 4 * W);
        lin(&mut add, &format!("{p}.mlp.c_proj"), 4 * W, W);
    }
    ln(&mut add, "wrapped.ln_post");
    lin(&mut add, "wrapped.output_proj", W, 2 * IN_CH);
    Checkpoint { name: "tiny".into(), tensors: t }
}

// ------------------------------------------------------------------ naive oracle (f64)

type M = Vec<Vec<f64>>; // [rows][cols]

fn get(ck: &Checkpoint, n: &str) -> Vec<f64> {
    ck.tensors[n].flatten_all().unwrap().to_dtype(DType::F64).unwrap().to_vec1().unwrap()
}

fn linear(ck: &Checkpoint, p: &str, x: &M) -> M {
    let w = get(ck, &format!("{p}.weight"));
    let b = get(ck, &format!("{p}.bias"));
    let (o, i) = (b.len(), x[0].len());
    x.iter().map(|r| (0..o).map(|j| b[j] + (0..i).map(|k| r[k] * w[j * i + k]).sum::<f64>()).collect()).collect()
}

fn layer_norm(ck: &Checkpoint, p: &str, x: &M) -> M {
    let (g, b) = (get(ck, &format!("{p}.weight")), get(ck, &format!("{p}.bias")));
    x.iter()
        .map(|r| {
            let n = r.len() as f64;
            let mean = r.iter().sum::<f64>() / n;
            let var = r.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
            r.iter().enumerate().map(|(j, v)| (v - mean) / (var + 1e-5).sqrt() * g[j] + b[j]).collect()
        })
        .collect()
}

fn gelu(x: f64) -> f64 {
    // exact GELU via erf (Abramowitz-Stegun 7.1.26 is too coarse; use libm-free series)
    0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

fn erf(x: f64) -> f64 {
    // erf via its Maclaurin series (|x| small here) with a continued-fraction tail for large |x|
    if x.abs() > 4.0 {
        return x.signum();
    }
    let mut sum = x;
    let mut term = x;
    for n in 1..200 {
        term *= -x * x / n as f64;
        sum += term / (2 * n + 1) as f64;
    }
    2.0 / std::f64::consts::PI.sqrt() * sum
}

fn mlp(ck: &Checkpoint, p: &str, x: &M) -> M {
    let h: M = linear(ck, &format!("{p}.c_fc"), x).into_iter().map(|r| r.into_iter().map(gelu).collect()).collect();
    linear(ck, &format!("{p}.c_proj"), &h)
}

/// Upstream QKVMultiheadAttention for one sequence: qkv rows are per-head [q|k|v].
fn attention(qkv: &M) -> M {
    let t = qkv.len();
    let ch = W / HEADS;
    let scale = 1.0 / (ch as f64).sqrt().sqrt();
    let mut out = vec![vec![0.0; W]; t];
    for h in 0..HEADS {
        let base = h * 3 * ch;
        let q = |i: usize, c: usize| qkv[i][base + c] * scale;
        let k = |i: usize, c: usize| qkv[i][base + ch + c] * scale;
        let v = |i: usize, c: usize| qkv[i][base + 2 * ch + c];
        for i in 0..t {
            let logits: Vec<f64> = (0..t).map(|j| (0..ch).map(|c| q(i, c) * k(j, c)).sum()).collect();
            let mx = logits.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = logits.iter().map(|l| (l - mx).exp()).collect();
            let z: f64 = e.iter().sum();
            for c in 0..ch {
                out[i][h * ch + c] = (0..t).map(|j| e[j] / z * v(j, c)).sum();
            }
        }
    }
    out
}

/// Whole forward for one batch row: x [d_latent], t, emb [CLIP] -> [2*d_latent].
fn oracle(ck: &Checkpoint, x: &[f64], t: f64, emb: &[f64]) -> Vec<f64> {
    let tokens: M = x.chunks(IN_CH).map(|c| c.to_vec()).collect(); // [N_CTX][IN_CH]
    let pos = get(ck, "wrapped.pos_emb");
    let h: M = linear(ck, "wrapped.input_proj", &tokens)
        .into_iter()
        .enumerate()
        .map(|(i, r)| r.into_iter().enumerate().map(|(j, v)| v + pos[i * W + j]).collect())
        .collect();
    let half = W / 2;
    let te: Vec<f64> = (0..W)
        .map(|j| {
            let f = (-(10000f64).ln() * (j % half) as f64 / half as f64).exp();
            if j < half { (t * f).cos() } else { (t * f).sin() }
        })
        .collect();
    let t_tok = mlp(ck, "wrapped.time_embed", &vec![te]).remove(0);
    let scaled: Vec<f64> = emb.iter().map(|v| v * (CLIP as f64).sqrt()).collect();
    let c_tok = linear(ck, "wrapped.clip_embed", &vec![scaled]).remove(0);
    let mut seq = vec![c_tok, t_tok];
    seq.extend(h);
    let mut h = layer_norm(ck, "wrapped.ln_pre", &seq);
    for l in 0..LAYERS {
        let p = format!("wrapped.backbone.resblocks.{l}");
        let a = linear(ck, &format!("{p}.attn.c_proj"), &attention(&linear(ck, &format!("{p}.attn.c_qkv"), &layer_norm(ck, &format!("{p}.ln_1"), &h))));
        h = h.iter().zip(&a).map(|(r, s)| r.iter().zip(s).map(|(x, y)| x + y).collect()).collect();
        let m = mlp(ck, &format!("{p}.mlp"), &layer_norm(ck, &format!("{p}.ln_2"), &h));
        h = h.iter().zip(&m).map(|(r, s)| r.iter().zip(s).map(|(x, y)| x + y).collect()).collect();
    }
    let h = layer_norm(ck, "wrapped.ln_post", &h);
    let out = linear(ck, "wrapped.output_proj", &h[2..].to_vec()); // [N_CTX][2*IN_CH]
    let eps = out.iter().flat_map(|r| r[..IN_CH].to_vec());
    let var = out.iter().flat_map(|r| r[IN_CH..].to_vec());
    eps.chain(var).collect()
}

fn tiny_inputs() -> (Tensor, Tensor, Tensor) {
    let dev = Device::Cpu;
    let x: Vec<f32> = (0..2 * N_CTX * IN_CH).map(|i| ((i * 37 % 23) as f32 - 11.0) / 7.0).collect();
    let emb: Vec<f32> = (0..2 * CLIP).map(|i| if i < CLIP { ((i * 13 % 7) as f32 - 3.0) / 5.0 } else { 0.0 }).collect();
    (
        Tensor::from_vec(x, (2, N_CTX * IN_CH), &dev).unwrap(),
        Tensor::new(&[512f32, 37.0], &dev).unwrap(),
        Tensor::from_vec(emb, (2, CLIP), &dev).unwrap(),
    )
}

fn oracle_batch(ck: &Checkpoint, x: &Tensor, t: &Tensor, emb: &Tensor) -> Tensor {
    let xs = x.to_dtype(DType::F64).unwrap().to_vec2::<f64>().unwrap();
    let ts = t.to_dtype(DType::F64).unwrap().to_vec1::<f64>().unwrap();
    let es = emb.to_dtype(DType::F64).unwrap().to_vec2::<f64>().unwrap();
    let rows: Vec<Vec<f64>> = (0..xs.len()).map(|b| oracle(ck, &xs[b], ts[b], &es[b])).collect();
    Tensor::new(rows, &Device::Cpu).unwrap()
}

#[test]
fn tiny_model_matches_naive_upstream_math() {
    let ck = tiny_checkpoint();
    let model = Text300M::new(&ck, &tiny_config(), Precision::F32).unwrap();
    let (x, t, emb) = tiny_inputs();
    let got = model.forward(&x, &t, &emb).unwrap();
    assert_eq!(got.dims(), &[2, 2 * N_CTX * IN_CH]);
    let a = agreement(&got, &oracle_batch(&ck, &x, &t, &emb)).unwrap();
    assert!(a.rel_l2 < 1e-5 && 1.0 - a.min_cos < 1e-9, "{a:?}");
}

#[test]
fn fast_paths_are_exact_in_f32() {
    // In f32, the fast paths are algebraically identical rewrites: results must agree
    // to f32 rounding (softmax_f16 is a no-op in f32; scale folding and bias fusion are exact algebra).
    let ck = tiny_checkpoint();
    let (x, t, emb) = tiny_inputs();
    let base = Text300M::new(&ck, &tiny_config(), Precision::F32).unwrap().forward(&x, &t, &emb).unwrap();
    for fast in [
        FastPaths { fold_qk_scale: true, ..Default::default() },
        FastPaths { fused_bias: true, ..Default::default() },
        FastPaths::all(),
    ] {
        let m = Text300M::with_options(&ck, &tiny_config(), Precision::F32, fast, None).unwrap();
        let a = agreement(&m.forward(&x, &t, &emb).unwrap(), &base).unwrap();
        assert!(a.rel_l2 < 1e-6, "{fast:?}: {a:?}");
    }
}

#[test]
fn timestep_embedding_matches_formula() {
    let ck = tiny_checkpoint();
    let model = Text300M::new(&ck, &tiny_config(), Precision::F32).unwrap();
    let e = model.timestep_embedding(&Tensor::new(&[0f32, 1.0, 1023.0], &Device::Cpu).unwrap(), 8).unwrap();
    let e = e.to_vec2::<f32>().unwrap();
    assert_eq!(e[0], vec![1., 1., 1., 1., 0., 0., 0., 0.]);
    for (j, f) in [1.0f64, 0.1, 0.01, 0.001].iter().enumerate() {
        assert!((e[2][j] as f64 - (1023.0 * f).cos()).abs() < 1e-3, "cos {j}");
        assert!((e[2][j + 4] as f64 - (1023.0 * f).sin()).abs() < 1e-3, "sin {j}");
    }
}

#[test]
fn trace_records_every_stage() {
    let ck = tiny_checkpoint();
    let model = Text300M::new(&ck, &tiny_config(), Precision::F32).unwrap();
    let (x, t, emb) = tiny_inputs();
    let mut tr = Trace::default();
    let out = model.forward_traced(&x, &t, &emb, Some(&mut tr)).unwrap();
    for s in ["input_proj", "pos_added", "time_embed", "clip_embed", "ln_pre", "blk0_qkv", "blk0_attn", "block_00", "block_01", "ln_post", "output"] {
        assert!(tr.get(s).is_some(), "missing stage {s}");
    }
    assert_eq!(tr.get("ln_pre").unwrap().dims(), &[2, N_CTX + 2, W]);
    assert_eq!(tr.get("output").unwrap().dims(), out.dims());
}

// ------------------------------------------------------------------ real weights vs PyTorch

fn weights() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("weights")
}

/// Max allowed (rel_l2 vs PyTorch, 1-cos) on the stages that matter.
fn check(device: &Device, precision: Precision, fast: FastPaths, reference: &str, rel: f64, cos: f64) {
    let cfg = Configs::load(weights().join("configs.json")).unwrap();
    let ck = Checkpoint::load("text_cond", weights().join("text_cond.safetensors"), &Device::Cpu).unwrap();
    let model = Text300M::with_options(&ck, &cfg.text300m, precision, fast, Some(device)).unwrap();
    let r = candle_core::safetensors::load(weights().join(format!("text300m_reference_{reference}.safetensors")), device).unwrap();
    let mut tr = Trace::default();
    model.forward_traced(&r["x"], &r["t"], &r["emb"], Some(&mut tr)).unwrap();
    let mut stages: Vec<String> = ["input_proj", "time_embed", "clip_embed", "ln_pre", "ln_post", "output"].map(String::from).to_vec();
    stages.extend((0..24).map(|i| format!("block_{i:02}")));
    for s in &stages {
        let a = agreement(tr.get(s).unwrap(), &r[s.as_str()]).unwrap();
        assert!(a.rel_l2 <= rel && 1.0 - a.min_cos <= cos, "{s}: {a:?} exceeds rel {rel}, 1-cos {cos}");
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs ./weights"]
fn cuda_f32_matches_pytorch_f32() {
    check(&Device::new_cuda(0).unwrap(), Precision::F32, FastPaths::default(), "f32", 3e-6, 1e-10);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs ./weights"]
fn cuda_f16_matches_pytorch_autocast() {
    // PyTorch's own fp16-vs-fp32 gap is up to ~6e-4 (ln_post); allow 2x.
    check(&Device::new_cuda(0).unwrap(), Precision::F16Autocast, FastPaths::default(), "f16", 2e-3, 1e-5);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs ./weights"]
fn cuda_f16_fast_paths_match_pytorch_autocast() {
    check(&Device::new_cuda(0).unwrap(), Precision::F16Autocast, FastPaths::all(), "f16", 2e-3, 1e-5);
}

#[test]
#[ignore = "needs ./weights; slow on CPU"]
fn cpu_f32_matches_pytorch_f32() {
    check(&Device::Cpu, Precision::F32, FastPaths::default(), "f32", 3e-6, 1e-10);
}
