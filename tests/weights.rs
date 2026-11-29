//! Weight-loading tests.
//!
//! The synthetic tests always run. Tests marked `#[ignore]` need the converted
//! checkpoints in ./weights (run `scripts/convert_weights.py` first), then:
//!   cargo test --release -- --ignored
//!   cargo test --release --features cuda -- --ignored

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use shap_e::config::Configs;
use shap_e::device::parse_device;
use shap_e::reference::{CheckpointRef, TensorRef, load_reference, verify};
use shap_e::weights::Checkpoint;

fn tmp_file(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("shap-e-rs-test-{}-{name}", std::process::id()))
}

fn synthetic(path: &Path) -> HashMap<String, Tensor> {
    let dev = Device::Cpu;
    let mut m = HashMap::new();
    m.insert("a.weight".to_string(), Tensor::arange(0f32, 12.0, &dev).unwrap().reshape((3, 4)).unwrap());
    m.insert("a.bias".to_string(), Tensor::new(&[0.5f32, -1.5, 2.25], &dev).unwrap());
    m.insert("b.half".to_string(), Tensor::new(&[1.0f32, 0.333], &dev).unwrap().to_dtype(DType::F16).unwrap());
    m.insert("c.int".to_string(), Tensor::new(&[7i64], &dev).unwrap());
    candle_core::safetensors::save(&m, path).unwrap();
    m
}

fn reference_for(m: &HashMap<String, Tensor>) -> CheckpointRef {
    let tensors = m
        .iter()
        .map(|(k, t)| {
            let v = t.flatten_all().unwrap().to_dtype(DType::F64).unwrap().to_vec1::<f64>().unwrap();
            let idx: Vec<usize> = (0..v.len()).collect();
            let r = TensorRef {
                shape: t.dims().to_vec(),
                dtype: shap_e::reference::torch_dtype_name(t.dtype()).into(),
                numel: v.len(),
                sum: v.iter().sum(),
                abs_sum: v.iter().map(|x| x.abs()).sum(),
                sample_val: v.clone(),
                sample_idx: idx,
            };
            (k.clone(), r)
        })
        .collect();
    CheckpointRef { file: String::new(), n_tensors: m.len(), n_params: m.values().map(Tensor::elem_count).sum(), tensors }
}

#[test]
fn synthetic_roundtrip_names_shapes_dtypes() {
    let path = tmp_file("roundtrip.safetensors");
    let orig = synthetic(&path);
    let c = Checkpoint::load_host("syn", &path).unwrap();
    std::fs::remove_file(&path).ok();
    assert_eq!(c.tensors.len(), 4);
    assert_eq!(c.n_params(), 12 + 3 + 2 + 1);
    assert_eq!(c.n_bytes(), 15 * 4 + 2 * 2 + 8);
    assert_eq!(c.get("a.weight", &[3, 4]).unwrap().to_vec2::<f32>().unwrap()[2], vec![8.0, 9.0, 10.0, 11.0]);
    assert!(c.get("a.weight", &[4, 3]).is_err());
    assert!(c.get("missing", &[1]).is_err());
    assert_eq!(c.tensors["b.half"].dtype(), DType::F16);
    assert_eq!(c.param_groups(1)["a"], (2, 15));
    assert!(verify(&c, &reference_for(&orig)).unwrap().ok());
}

#[test]
fn verify_detects_corruption() {
    let path = tmp_file("corrupt.safetensors");
    let orig = synthetic(&path);
    let mut c = Checkpoint::load_host("syn", &path).unwrap();
    std::fs::remove_file(&path).ok();
    let want = reference_for(&orig);
    c.tensors.insert("a.bias".into(), Tensor::new(&[0.5f32, -1.5, 2.0], &Device::Cpu).unwrap());
    let r = verify(&c, &want).unwrap();
    assert!(!r.ok());
    assert!(r.errors.iter().any(|e| e.starts_with("a.bias")));
    c.tensors.remove("c.int");
    assert!(verify(&c, &want).unwrap().errors.iter().any(|e| e.contains("missing tensor c.int")));
}

#[test]
fn cast_floats_is_exact_for_f16_and_skips_ints() {
    let path = tmp_file("cast.safetensors");
    synthetic(&path);
    let c = Checkpoint::load_host("syn", &path).unwrap().cast_floats(DType::F32).unwrap();
    std::fs::remove_file(&path).ok();
    assert_eq!(c.tensors["b.half"].dtype(), DType::F32);
    assert_eq!(c.tensors["b.half"].to_vec1::<f32>().unwrap()[1], half::f16::from_f32(0.333).to_f32());
    assert_eq!(c.tensors["c.int"].dtype(), DType::I64);
}

#[test]
fn device_parsing() {
    assert!(parse_device("cpu").unwrap().is_cpu());
    assert!(parse_device("tpu").is_err());
    #[cfg(not(feature = "cuda"))]
    assert!(parse_device("cuda").is_err());
}

// ---- tests on the real converted checkpoints ----

fn weights_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("weights")
}

fn verify_all_on(device: &Device) {
    let reference = load_reference(weights_dir().join("reference.json")).expect("run scripts/convert_weights.py first");
    for (name, want) in &reference {
        let c = Checkpoint::load(name, weights_dir().join(&want.file), device).unwrap();
        let r = verify(&c, want).unwrap();
        assert!(r.ok(), "{name}: {:?}", &r.errors[..r.errors.len().min(5)]);
        assert_eq!(r.checked, want.n_tensors);
    }
}

#[test]
#[ignore = "needs ./weights"]
fn real_weights_match_reference_cpu() {
    verify_all_on(&Device::Cpu);
}

#[test]
#[ignore = "needs ./weights"]
#[cfg(feature = "cuda")]
fn real_weights_match_reference_cuda() {
    verify_all_on(&Device::new_cuda(0).unwrap());
}

#[test]
#[ignore = "needs ./weights"]
fn real_configs_and_key_shapes() {
    let cfg = Configs::load(weights_dir().join("configs.json")).unwrap();
    let t = &cfg.text300m.inner;
    assert_eq!((t.width, t.layers, t.heads), (1024, 24, 16));
    assert_eq!(cfg.text300m.latent_ctx, 1024);
    assert_eq!(cfg.text300m.d_latent, 1024 * 1024);
    assert_eq!((cfg.diffusion.timesteps, cfg.diffusion.schedule.as_str()), (1024, "exp"));

    let c = Checkpoint::load_host("text_cond", weights_dir().join("text_cond.safetensors")).unwrap();
    assert_eq!(c.n_params(), 315_692_032);
    c.get("wrapped.pos_emb", &[1024, 1024]).unwrap();
    c.get("wrapped.clip_embed.weight", &[t.width, 768]).unwrap();
    c.get("wrapped.output_proj.weight", &[2 * t.width, t.width]).unwrap();
    for l in 0..t.layers {
        c.get(&format!("wrapped.backbone.resblocks.{l}.attn.c_qkv.weight"), &[3 * t.width, t.width]).unwrap();
    }
}
