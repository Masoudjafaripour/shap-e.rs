//! shap-e-rs command-line tool.
//!
//!   shap-e-rs smoke      [--device D]                 basic tensor ops, checked against CPU
//!   shap-e-rs inspect    [--weights DIR]              names/shapes/dtypes/param counts + configs
//!   shap-e-rs verify     [--device D] [--weights DIR] compare loaded weights to reference.json
//!   shap-e-rs bench-load [--device D] [--weights DIR] [--only NAME] [--repeats N] [--json] [--direct]
//!   shap-e-rs tokenize   TEXT...                      CLIP token ids
//!   shap-e-rs clip       [--device D] [--dtype auto|f32|f16] [--repeats N] [--json]
//!                        encode the benchmark prompts, compare every stage with the
//!                        PyTorch reference, report latency and memory
//!   shap-e-rs text300m   [--device D] [--dtype f16|f32] [--batch B] [--warmup N] [--repeats N] [--json] [--no-parity] [--fast all|softmax,scale,bias]
//!                        text300M forward: parity vs PyTorch (every stage), latency, memory
//!
//! D is cpu (default), cuda or cuda:N. DIR defaults to ./weights.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::{D, DType, Device, Tensor};
use shap_e::clip::{ClipTextEncoder, ClipTokenizer};
use shap_e::conditioning::{ClipEmbedProjection, TextConditioner, with_guidance_batch};
use shap_e::config::Configs;
use shap_e::device::{parse_device, sync};
use shap_e::mem::{gpu_mib_this_process, rss_mib};
use shap_e::reference::{agreement, load_reference, verify};
use shap_e::text300m::{FastPaths, Precision, Text300M, Trace};
use shap_e::weights::Checkpoint;

const CHECKPOINTS: [&str; 3] = ["text_cond", "transmitter", "clip_text"];

struct Args {
    cmd: String,
    device: String,
    weights: PathBuf,
    only: Option<String>,
    repeats: usize,
    json: bool,
    direct: bool,
    dtype: String,
    rest: Vec<String>,
    batch: usize,
    warmup: usize,
}

fn parse_args() -> Result<Args> {
    let mut it = std::env::args().skip(1);
    let cmd = it.next().unwrap_or_else(|| "help".into());
    let mut a = Args { cmd, device: "cpu".into(), weights: "weights".into(), only: None, repeats: 3, json: false, direct: false, dtype: "auto".into(), rest: vec![], batch: 2, warmup: 5 };
    while let Some(flag) = it.next() {
        let mut val = || it.next().with_context(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--device" => a.device = val()?,
            "--weights" => a.weights = val()?.into(),
            "--only" => a.only = Some(val()?),
            "--repeats" => a.repeats = val()?.parse()?,
            "--json" => a.json = true,
            "--direct" => a.direct = true,
            "--dtype" => a.dtype = val()?,
            "--batch" => a.batch = val()?.parse()?,
            "--no-parity" => a.rest.push("no-parity".into()),
            "--fast" => a.rest.push(format!("fast={}", val()?)),
            "--warmup" => a.warmup = val()?.parse()?,
            f if f.starts_with("--") => bail!("unknown flag {f}"),
            _ => a.rest.push(flag),
        }
    }
    Ok(a)
}

fn main() -> Result<()> {
    let args = parse_args()?;
    match args.cmd.as_str() {
        "smoke" => smoke(&parse_device(&args.device)?),
        "inspect" => inspect(&args),
        "verify" => verify_cmd(&args),
        "bench-load" => bench_load(&args),
        "tokenize" => tokenize_cmd(&args),
        "clip" => clip_cmd(&args),
        "text300m" => text300m_cmd(&args),
        _ => {
            println!("usage: shap-e-rs <smoke|inspect|verify|bench-load|tokenize|clip|text300m> [--device cpu|cuda] [--weights DIR]");
            Ok(())
        }
    }
}

fn selected(args: &Args) -> Vec<&'static str> {
    CHECKPOINTS.into_iter().filter(|n| args.only.as_deref().is_none_or(|o| o == *n)).collect()
}

/// Basic ops on `device`, compared with the same ops on CPU.
fn smoke(device: &Device) -> Result<()> {
    println!("device: {device:?}");
    let a = Tensor::randn(0f32, 1.0, (64, 128), &Device::Cpu)?;
    let b = Tensor::randn(0f32, 1.0, (128, 32), &Device::Cpu)?;
    let ops = |a: &Tensor, b: &Tensor| -> Result<Vec<Tensor>> {
        let mm = a.matmul(b)?;
        let sm = candle_core::Tensor::exp(&(mm.broadcast_sub(&mm.max_keepdim(D::Minus1)?)?))?;
        let sm = sm.broadcast_div(&sm.sum_keepdim(D::Minus1)?)?;
        let half = a.to_dtype(DType::F16)?.matmul(&b.to_dtype(DType::F16)?)?.to_dtype(DType::F32)?;
        Ok(vec![mm, sm, (a.sqr()?.mean_all()? + 1.0)?.sqrt()?, half])
    };
    let cpu = ops(&a, &b)?;
    let dev = ops(&a.to_device(device)?, &b.to_device(device)?)?;
    for (name, (c, d)) in ["matmul f32", "softmax", "rms", "matmul f16"].iter().zip(cpu.iter().zip(&dev)) {
        let diff = (c - d.to_device(&Device::Cpu)?)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        let tol = if name.contains("f16") { 5e-2 } else { 1e-3 };
        println!("  {name:11} shape {:?}  max|cpu-dev| = {diff:.2e}  {}", d.dims(), if diff <= tol { "ok" } else { "FAIL" });
        if diff > tol {
            bail!("{name} mismatch");
        }
    }
    println!("smoke test passed");
    Ok(())
}

fn inspect(args: &Args) -> Result<()> {
    for name in selected(args) {
        let c = Checkpoint::load_host(name, args.weights.join(format!("{name}.safetensors")))?;
        println!(
            "== {name}: {} tensors, {:.2}M params, {:.0} MiB, dtypes {:?}",
            c.tensors.len(),
            c.n_params() as f64 / 1e6,
            c.n_bytes() as f64 / 2f64.powi(20),
            c.dtype_counts()
        );
        for (prefix, (n, p)) in c.param_groups(2) {
            println!("   {prefix:40} {n:4} tensors {:9.2}M", p as f64 / 1e6);
        }
    }
    let cfg = Configs::load(args.weights.join("configs.json"))?;
    let t = &cfg.text300m.inner;
    println!(
        "text300M: {} / {}: width {}, layers {}, heads {}, latent_ctx {}, d_latent {}",
        cfg.text300m.name, t.name, t.width, t.layers, t.heads, cfg.text300m.latent_ctx, cfg.text300m.d_latent
    );
    println!("diffusion: {:?}", cfg.diffusion);
    Ok(())
}

fn verify_cmd(args: &Args) -> Result<()> {
    let device = parse_device(&args.device)?;
    let reference = load_reference(args.weights.join("reference.json"))?;
    let mut all_ok = true;
    for name in selected(args) {
        let want = reference.get(name).with_context(|| format!("{name} not in reference.json"))?;
        let c = Checkpoint::load(name, args.weights.join(&want.file), &device)?;
        let r = verify(&c, want)?;
        println!(
            "{name:12} on {:?}: {}/{} tensors, {} params, max sum rel err {:.1e}: {}",
            device.location(),
            r.checked,
            want.n_tensors,
            c.n_params(),
            r.max_sum_rel_err,
            if r.ok() { "OK" } else { "FAILED" }
        );
        for e in r.errors.iter().take(10) {
            println!("    {e}");
        }
        all_ok &= r.ok();
    }
    if !all_ok {
        bail!("verification failed");
    }
    Ok(())
}

fn bench_load(args: &Args) -> Result<()> {
    let device = parse_device(&args.device)?;
    let ctx_gpu = if device.is_cuda() {
        // Create the CUDA context up front so it is not billed to the first load.
        Tensor::zeros(1, DType::F32, &device)?;
        sync(&device)?;
        gpu_mib_this_process()
    } else {
        None
    };
    let mut results = vec![];
    for name in selected(args) {
        let path = args.weights.join(format!("{name}.safetensors"));
        let file_mib = std::fs::metadata(&path)?.len() as f64 / 2f64.powi(20);
        for rep in 0..args.repeats {
            let rss0 = rss_mib().map(|r| r.0);
            if args.direct {
                // One pass: tensors go mmap -> device one at a time (no full host copy).
                let t0 = Instant::now();
                let on_dev = Checkpoint::load_direct(name, &path, &device)?;
                sync(&device)?;
                let t = t0.elapsed().as_secs_f64();
                let (rss_now, rss_peak) = rss_mib().unwrap_or_default();
                let row = serde_json::json!({
                    "checkpoint": name, "rep": rep, "device": args.device, "mode": "direct",
                    "file_mib": file_mib, "n_params": on_dev.n_params(), "total_s": t,
                    "rss_before_mib": rss0, "rss_after_mib": rss_now, "rss_peak_mib": rss_peak,
                    "gpu_process_mib": gpu_mib_this_process(), "gpu_context_mib": ctx_gpu,
                });
                if !args.json {
                    println!("{name:12} rep {rep}: direct {t:6.3}s  rss peak {rss_peak:.0} MiB");
                }
                results.push(row);
                continue;
            }
            let t0 = Instant::now();
            let host = Checkpoint::load_host(name, &path)?;
            let t_read = t0.elapsed().as_secs_f64();
            let rss_host = rss_mib().map(|r| r.0);
            let t1 = Instant::now();
            let on_dev = host.to_device(&device)?;
            sync(&device)?;
            let t_xfer = t1.elapsed().as_secs_f64();
            let gpu = gpu_mib_this_process();
            let (rss_now, rss_peak) = rss_mib().unwrap_or_default();
            let row = serde_json::json!({
                "checkpoint": name, "rep": rep, "device": args.device, "mode": "split",
                "file_mib": file_mib, "n_params": on_dev.n_params(),
                "read_s": t_read, "to_device_s": t_xfer, "total_s": t_read + t_xfer,
                "rss_before_mib": rss0, "rss_after_read_mib": rss_host,
                "rss_after_mib": rss_now, "rss_peak_mib": rss_peak,
                "gpu_process_mib": gpu, "gpu_context_mib": ctx_gpu,
            });
            if !args.json {
                println!(
                    "{name:12} rep {rep}: read {t_read:6.3}s  to_device {t_xfer:6.3}s  ({:5.2} GB/s read)  rss {:.0}->{:.0} MiB peak {:.0}  gpu(proc) {}",
                    file_mib / 1024.0 / t_read,
                    rss0.unwrap_or(0.0),
                    rss_now,
                    rss_peak,
                    gpu.map_or("-".into(), |g| format!("{g:.0} MiB"))
                );
            }
            results.push(row);
            drop(on_dev);
        }
    }
    if args.json {
        println!("{}", serde_json::to_string_pretty(&results)?);
    }
    Ok(())
}

const PROMPTS: [&str; 3] = ["a shark", "a red wooden chair", "an airplane"];

fn tokenize_cmd(args: &Args) -> Result<()> {
    let tok = ClipTokenizer::from_file(args.weights.join("clip_tokenizer.json"))?;
    for text in &args.rest {
        let ids = tok.encode(text)?;
        println!("{text:?} -> {:?}  (cleaned {:?})", ids, tok.clean(text)?);
    }
    Ok(())
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Encode the benchmark prompts, compare every stage with PyTorch, time it.
fn clip_cmd(args: &Args) -> Result<()> {
    let device = parse_device(&args.device)?;
    // Upstream parity: fp32 on CPU, fp16 on CUDA (clip.load keeps CUDA models in fp16).
    let dtype = match args.dtype.as_str() {
        "auto" => if device.is_cuda() { DType::F16 } else { DType::F32 },
        "f32" => DType::F32,
        "f16" => DType::F16,
        d => bail!("unknown dtype {d}"),
    };
    if device.is_cuda() {
        Tensor::zeros(1, DType::F32, &device)?;
        sync(&device)?;
    }
    let gpu_ctx = gpu_mib_this_process();
    let rss0 = rss_mib().map(|r| r.0);

    let t = Instant::now();
    let tokenizer = ClipTokenizer::from_file(args.weights.join("clip_tokenizer.json"))?;
    let t_tok_load = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let clip_ckpt = Checkpoint::load("clip_text", args.weights.join("clip_text.safetensors"), &device)?;
    let text_cond = Checkpoint::load_subset("text_cond", args.weights.join("text_cond.safetensors"), &["wrapped.clip_embed."], &device)?;
    sync(&device)?;
    let t_weights = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let clip = ClipTextEncoder::new(&clip_ckpt, dtype)?;
    let clip_embed = ClipEmbedProjection::new(&text_cond, clip.config.projection_dim, 1024)?;
    drop((clip_ckpt, text_cond)); // the model holds what it needs
    sync(&device)?;
    let t_build = t.elapsed().as_secs_f64();
    let cond = TextConditioner { tokenizer, clip, clip_embed };
    let rss_loaded = rss_mib().map(|r| r.0);
    let gpu_loaded = gpu_mib_this_process();

    // Timed stages (first call includes CUDA kernel/cuBLAS warm-up).
    let timed = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
        sync(&device)?;
        let t = Instant::now();
        f()?;
        sync(&device)?;
        Ok(t.elapsed().as_secs_f64())
    };
    let mut first = None;
    let (mut tok_t, mut enc_t, mut proj_t) = (vec![], vec![], vec![]);
    for _ in 0..args.repeats.max(1) + 1 {
        let mut tokens = None;
        let a = timed(&mut || { tokens = Some(cond.tokens(&PROMPTS)?); Ok(()) })?;
        let tokens = tokens.unwrap();
        let mut emb = None;
        let b = timed(&mut || { emb = Some(cond.clip.embed(&tokens)?); Ok(()) })?;
        let emb = emb.unwrap();
        let c = timed(&mut || { cond.cond_tokens(&with_guidance_batch(&emb)?, dtype)?; Ok(()) })?;
        if first.is_none() { first = Some((a, b, c)); continue; }
        tok_t.push(a); enc_t.push(b); proj_t.push(c);
    }
    let (rss_now, rss_peak) = rss_mib().unwrap_or_default();
    let gpu_peak = gpu_mib_this_process();

    // Numerical comparison against the PyTorch reference for the same device type.
    let ref_name = if device.is_cuda() && dtype == DType::F16 { "cuda" } else { "cpu" };
    let reference = candle_core::safetensors::load(args.weights.join(format!("clip_reference_{ref_name}.safetensors")), &Device::Cpu)?;
    let tokens = cond.tokens(&PROMPTS)?;
    let want_tokens = reference["tokens"].to_dtype(DType::U32)?.to_vec2::<u32>()?;
    let tokens_match = tokens.to_device(&Device::Cpu)?.to_vec2::<u32>()? == want_tokens;
    let trace = cond.clip.trace(&tokens)?;
    let cond_tok = cond.cond_tokens(&trace.embedding, dtype)?;
    let mut stages: Vec<(String, &Tensor)> = vec![("embed_in".into(), &trace.embed_in)];
    for (i, l) in trace.layers.iter().enumerate() { stages.push((format!("layer_{i:02}"), l)); }
    stages.extend([("ln_final".into(), &trace.ln_final), ("pooled".into(), &trace.pooled),
                   ("projected".into(), &trace.projected), ("embedding".into(), &trace.embedding),
                   ("cond_token".into(), &cond_tok)]);
    let mut cmp = serde_json::Map::new();
    if !args.json {
        println!("device {:?}, compute dtype {dtype:?}, reference: PyTorch {ref_name} ({})", device.location(),
                 if ref_name == "cuda" { "fp16 CLIP, fp16-autocast clip_embed" } else { "fp32" });
        println!("tokens match PyTorch: {tokens_match}");
        println!("  {:10} {:>10} {:>10} {:>10} {:>12}", "stage", "max_abs", "mean_abs", "rel_l2", "1-min_cos");
    }
    for (name, t) in &stages {
        let a = agreement(t, &reference[name.as_str()])?;
        if !args.json {
            println!("  {name:10} {:10.2e} {:10.2e} {:10.2e} {:12.2e}", a.max_abs, a.mean_abs, a.rel_l2, 1.0 - a.min_cos);
        }
        cmp.insert(name.clone(), serde_json::to_value(a)?);
    }
    let (f_tok, f_enc, f_proj) = first.unwrap();
    let report = serde_json::json!({
        "device": args.device, "dtype": format!("{dtype:?}"), "prompts": PROMPTS, "tokens_match": tokens_match,
        "load_s": {"tokenizer": t_tok_load, "weights": t_weights, "build": t_build},
        "first_call_s": {"tokenize": f_tok, "encode": f_enc, "clip_embed": f_proj},
        "warm_median_s": {"tokenize": median(tok_t.clone()), "encode": median(enc_t.clone()), "clip_embed": median(proj_t.clone())},
        "memory_mib": {"rss_start": rss0, "rss_after_load": rss_loaded, "rss_end": rss_now, "rss_peak": rss_peak,
                       "gpu_context": gpu_ctx, "gpu_after_load": gpu_loaded, "gpu_end": gpu_peak},
        "agreement": cmp,
    });
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("load: tokenizer {:.3}s, weights {:.3}s, build {:.3}s", t_tok_load, t_weights, t_build);
        println!("first call: tokenize {:.2} ms, encode {:.2} ms, clip_embed {:.2} ms", f_tok * 1e3, f_enc * 1e3, f_proj * 1e3);
        println!("warm median ({} runs, batch of 3): tokenize {:.3} ms, encode {:.2} ms, clip_embed {:.3} ms",
                 tok_t.len(), median(tok_t.clone()) * 1e3, median(enc_t.clone()) * 1e3, median(proj_t.clone()) * 1e3);
        println!("memory: {}", report["memory_mib"]);
    }
    Ok(())
}

/// text300M forward pass: per-stage parity against PyTorch and benchmark.
fn text300m_cmd(args: &Args) -> Result<()> {
    let device = parse_device(&args.device)?;
    let precision = match args.dtype.as_str() {
        "auto" => if device.is_cuda() { Precision::F16Autocast } else { Precision::F32 },
        "f16" => Precision::F16Autocast,
        "f32" => Precision::F32,
        d => bail!("unknown dtype {d} (f16 = torch fp16 autocast, f32)"),
    };
    let parity = !args.rest.iter().any(|r| r == "no-parity");
    // --fast all | softmax,scale,bias (any subset)
    let mut fast = FastPaths::default();
    if let Some(spec) = args.rest.iter().find_map(|r| r.strip_prefix("fast=")) {
        for f in spec.split(',') {
            match f {
                "all" => fast = FastPaths::all(),
                "softmax" => fast.softmax_f16 = true,
                "scale" => fast.fold_qk_scale = true,
                "bias" => fast.fused_bias = true,
                "none" => {}
                f => bail!("unknown fast path {f} (all, softmax, scale, bias)"),
            }
        }
    }
    if device.is_cuda() {
        Tensor::zeros(1, DType::F32, &device)?;
        sync(&device)?;
    }
    let gpu_ctx = gpu_mib_this_process();
    let cfg = Configs::load(args.weights.join("configs.json"))?;

    let t = Instant::now();
    // Load and cast on the host, then upload: only the final weights touch the GPU.
    let ck = Checkpoint::load("text_cond", args.weights.join("text_cond.safetensors"), &Device::Cpu)?;
    let model = Text300M::with_options(&ck, &cfg.text300m, precision, fast, Some(&device))?;
    drop(ck);
    sync(&device)?;
    let t_load = t.elapsed().as_secs_f64();
    let gpu_loaded = gpu_mib_this_process();
    let pool_loaded = pool_stats();
    let tag = if precision == Precision::F32 { "f32" } else { "f16" };
    let mut report = serde_json::json!({
        "device": args.device, "precision": format!("{precision:?}"), "fast_paths": format!("{fast:?}"), "load_s": t_load,
        "memory_mib": {"gpu_context": gpu_ctx, "gpu_after_load": gpu_loaded},
    });

    // ---- parity: identical inputs to PyTorch, every recorded stage
    if parity {
        let r = candle_core::safetensors::load(args.weights.join(format!("text300m_reference_{tag}.safetensors")), &device)?;
        // For f16, also measure distance to the f32 reference (= own rounding error),
        // next to PyTorch-f16's distance to it (the fp16 noise floor).
        let r32 = if tag == "f16" {
            Some(candle_core::safetensors::load(args.weights.join("text300m_reference_f32.safetensors"), &device)?)
        } else {
            None
        };
        let mut tr = Trace::default();
        let out = model.forward_traced(&r["x"], &r["t"], &r["emb"], Some(&mut tr))?;
        let _ = out;
        let mut cmp = serde_json::Map::new();
        if !args.json {
            println!("parity vs PyTorch ({tag}, batch {}):", r["x"].dim(0)?);
            print!("  {:16} {:>8} {:>10} {:>10} {:>10} {:>11}", "stage", "dtype", "max_abs", "mean_abs", "rel_l2", "1-min_cos");
            if r32.is_some() {
                print!("   {:>14} {:>14}", "rust-vs-f32ref", "torch-vs-f32ref");
            }
            println!();
        }
        for (name, t) in &tr.0 {
            let Some(want) = r.get(name.as_str()) else { continue };
            let a = agreement(t, want)?;
            let mut entry = serde_json::to_value(a)?;
            let floor = match &r32 {
                Some(r32) => {
                    let ours = agreement(t, &r32[name.as_str()])?;
                    let theirs = agreement(want, &r32[name.as_str()])?;
                    entry["rel_l2_vs_f32_ref"] = ours.rel_l2.into();
                    entry["torch_f16_rel_l2_vs_f32_ref"] = theirs.rel_l2.into();
                    Some((ours.rel_l2, theirs.rel_l2))
                }
                None => None,
            };
            if !args.json {
                print!("  {name:16} {:>8} {:10.2e} {:10.2e} {:10.2e} {:11.2e}", format!("{:?}", t.dtype()), a.max_abs, a.mean_abs, a.rel_l2, 1.0 - a.min_cos);
                if let Some((o, th)) = floor {
                    print!("   {o:14.2e} {th:14.2e}");
                }
                println!();
            }
            cmp.insert(name.clone(), entry);
        }
        report["agreement"] = cmp.into();
    }

    // ---- benchmark: random inputs of the requested batch, warm-up, synchronised timing
    let b = args.batch;
    let x = Tensor::randn(0f32, 1.0, (b, cfg.text300m.d_latent), &device)?;
    let tt = Tensor::new(vec![512f32; b], &device)?;
    let emb = Tensor::randn(0f32, 1.0, (b, 768), &device)?;
    for _ in 0..args.warmup {
        model.forward(&x, &tt, &emb)?;
    }
    sync(&device)?;
    pool_reset();
    let mut times = vec![];
    for _ in 0..args.repeats.max(1) {
        let t = Instant::now();
        let out = model.forward(&x, &tt, &emb)?;
        sync(&device)?;
        times.push(t.elapsed().as_secs_f64());
        drop(out);
    }
    let gpu_peak = gpu_mib_this_process();
    let pool_fwd = pool_stats();
    let med = median(times.clone());
    let min = times.iter().cloned().fold(f64::INFINITY, f64::min);
    let (_, rss_peak) = rss_mib().unwrap_or_default();
    report["bench"] = serde_json::json!({
        "batch": b, "warmup": args.warmup, "iters": times.len(),
        "median_ms": med * 1e3, "min_ms": min * 1e3, "mean_ms": times.iter().sum::<f64>() / times.len() as f64 * 1e3,
        "samples_per_s": b as f64 / med,
        "tokens_per_s": (b * (cfg.text300m.latent_ctx + 2)) as f64 / med,
    });
    report["memory_mib"]["gpu_process_end"] = serde_json::json!(gpu_peak);
    // weights resident after load, and the forward pass's peak live allocations
    report["memory_mib"]["pool_used_after_load"] = serde_json::json!(pool_loaded.map(|p| p.0));
    report["memory_mib"]["pool_peak_used_forward"] = serde_json::json!(pool_fwd.map(|p| p.1));
    report["memory_mib"]["pool_peak_reserved_forward"] = serde_json::json!(pool_fwd.map(|p| p.2));
    report["memory_mib"]["rss_peak"] = serde_json::json!(rss_peak);
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("load {:.2}s | batch {b}: median {:.2} ms, min {:.2} ms ({:.1} samples/s) | memory {}",
                 t_load, med * 1e3, min * 1e3, b as f64 / med, report["memory_mib"]);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn pool_stats() -> Option<(f64, f64, f64)> {
    shap_e::mem::cuda_pool::stats_mib(0)
}
#[cfg(not(feature = "cuda"))]
fn pool_stats() -> Option<(f64, f64, f64)> {
    None
}
#[cfg(feature = "cuda")]
fn pool_reset() {
    shap_e::mem::cuda_pool::reset_peaks(0)
}
#[cfg(not(feature = "cuda"))]
fn pool_reset() {}
