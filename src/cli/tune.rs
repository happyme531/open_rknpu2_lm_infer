use crate::model::{
    ModelOptions,
    batch::{self, BatchConfig},
};
use crate::{
    model::VisionDtype,
    npu::{self, Backend, FloatBackend},
    vision::ImageProcessor,
};
use anyhow::Context;
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{path::PathBuf, time::Instant};

pub(super) fn run(
    mut options: ModelOptions,
    vision: bool,
    images: Vec<PathBuf>,
    batches: Vec<usize>,
    report: Option<PathBuf>,
    batch: Option<BatchConfig>,
) -> Result<()> {
    ensure!(options.tune, "tune cannot be combined with --no-tune");
    options.tune_search = true;
    let start = Instant::now();
    let mut result = if vision {
        vision_profiles(options, images)?
    } else if let Some(config) = batch {
        ensure!(
            batches.iter().all(|m| (1..=config.max_rows).contains(m)),
            "tuning batches must be within 1..ubatch-size"
        );
        let model = batch::load(options, config)?;
        json!({"mode": "text", "parallel": config.slots, "ubatch_size": config.max_rows,
            "kv_pool_tokens": config.kv_pool_tokens, "ssm_checkpoints": config.ssm_checkpoints,
            "batches": config.decoder_buckets(), "head_batches": config.head_buckets(), "stats": model.stats()})
    } else {
        text_profiles(options, batches)?
    };
    result["elapsed_seconds"] = json!(start.elapsed().as_secs_f64());
    eprintln!(
        "Tuning complete: {:.1}s; cache hits={}, searched={}",
        start.elapsed().as_secs_f64(),
        result["stats"]["tune_cache_hits"],
        result["stats"]["tune_calls"]
    );
    if let Some(path) = report {
        std::fs::write(path, serde_json::to_vec_pretty(&result)?)?;
    }
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

fn text_profiles(options: ModelOptions, mut batches: Vec<usize>) -> Result<Value> {
    if batches.is_empty() {
        batches = vec![1, options.chunk];
    }
    ensure!(
        batches.iter().all(|&m| m > 0 && m <= options.chunk),
        "tuning batches must be within 1..ubatch-size"
    );
    batches.sort_unstable();
    batches.dedup();
    eprintln!(
        "Tuning: loading model; cache={} (existing entries are reused)",
        options.tune_cache.display()
    );
    let mut model = crate::model::load(options)?;
    for (index, &rows) in batches.iter().enumerate() {
        eprintln!("Tuning batch {}/{}: M={rows}", index + 1, batches.len());
        model.prepare(rows)?;
    }
    Ok(json!({"mode":"text", "batches":batches, "stats":model.stats()}))
}

fn vision_profiles(mut options: ModelOptions, images: Vec<PathBuf>) -> Result<Value> {
    crate::model::ensure_enabled(&options.path)?;
    let processor =
        ImageProcessor::load(&options.path)?.context("model has no supported vision encoder")?;
    let mut inputs = Vec::new();
    let mut rows = Vec::new();
    for path in images {
        let image = processor
            .prepare(&std::fs::read(&path).with_context(|| format!("read {}", path.display()))?)?;
        let m = image.patch_rows();
        let (width, height, grids) = match &image.data {
            crate::vision::PreparedImageData::Qwen35 {
                grid: [_, h, w], ..
            } => (w * 16, h * 16, vec![[*h, *w]]),
            crate::vision::PreparedImageData::MiniCpmV47 { crops, .. } => {
                let [h, w] = crops[0].grid_hw;
                (w * 14, h * 14, crops.iter().map(|c| c.grid_hw).collect())
            }
        };
        eprintln!(
            "Vision input {}: {width}x{height}, {m} patches across {} crops, {} image tokens",
            path.display(),
            grids.len(),
            image.tokens()
        );
        inputs.push(json!({"path":path, "width":width, "height":height,
            "grid_hw":grids, "patches":m, "image_tokens":image.tokens()}));
        rows.push(m);
    }
    if rows.is_empty() {
        let root: Value =
            serde_json::from_slice(&std::fs::read(options.path.join("config.json"))?)?;
        if root["model_type"] == "minicpmv4_7" {
            let factor = crate::vision::DownsampleMode::from_config(&root)?.output_factor(&root)?;
            let m = 32usize.div_ceil(factor) * factor;
            rows = vec![m * m, 3 * m * m];
            eprintln!(
                "Vision input presets: one or three {m}x{m} patch grids; use --image PATH for your inputs"
            );
        } else {
            eprintln!(
                "Vision input presets: 256x256, 384x256, 512x512; use --image PATH for your inputs"
            );
            rows = vec![256, 384, 1024];
        }
    }
    rows.sort_unstable();
    rows.dedup();
    let shapes = crate::model::vision_tuning_shapes(&options.path, &rows)?;
    npu::configure_cpu(&mut options)?;
    eprintln!(
        "Tuning ViT {}: {} shapes; cache={}",
        options.vision_dtype.as_str(),
        shapes.len(),
        options.tune_cache.join("floating").display()
    );
    let device = Backend::new(&options, 11)?;
    let backend = match options.vision_dtype {
        VisionDtype::Fp16 => FloatBackend::fp16_storage(device.clone()),
        VisionDtype::Fp32 => FloatBackend::new(device.clone()),
    };
    let mut profiles = Vec::new();
    let started = Instant::now();
    for (index, shape) in shapes.iter().enumerate() {
        eprintln!(
            "Vision {} {}/{} · current {}: {} M={} K={} N={} · elapsed {:.1}s · ETA {}",
            crate::progress::bar(index, shapes.len()),
            index,
            shapes.len(),
            index + 1,
            shape.name,
            shape.rows,
            shape.k,
            shape.n,
            started.elapsed().as_secs_f64(),
            crate::progress::eta(index, shapes.len(), started.elapsed().as_secs_f64()),
        );
        backend.prepare_with_activation(shape.k, shape.n, shape.rows, shape.activation)?;
        let mut profile = backend.profile_with_activation(shape.k, shape.n, shape.activation)?;
        profile["projection"] = json!(shape.name);
        profiles.push(profile);
    }
    eprintln!(
        "Vision {} {}/{} (100%) · elapsed {:.1}s · ETA 0.0s",
        crate::progress::bar(shapes.len(), shapes.len()),
        shapes.len(),
        shapes.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(
        json!({"mode":"vision", "vision_dtype":options.vision_dtype.as_str(),
        "rows":rows, "images":inputs, "profiles":profiles, "stats":device.stats()}),
    )
}
