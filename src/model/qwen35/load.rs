use super::{
    config::{Config, ExpertLayout, LayerType},
    decoder::{Buffers, FeedForward, Layer, LayerSeqState, MixerWeights as DecoderMixer},
    head,
    runtime::{Qwen35, SeqState, Weights},
};
use crate::layers::gated_delta::{LayerState, MixerWeights};
use crate::model::trace::Trace;
use crate::{
    model::{
        ModelInfo, ModelOptions,
        batch::{self, BatchConfig, runtime::SeqPool},
        checkpoint::QuantLoader,
        cpu::Cpu,
        projection::{Linear, Projection},
    },
    npu::Backend,
};
use anyhow::{Result, ensure};
use serde_json::Value;
use std::{sync::Arc, time::Instant};

fn vector(loader: &QuantLoader, name: &str, width: usize) -> Result<Vec<f32>> {
    let tensor = loader.store.get(name)?;
    tensor.require_shape(&[width], name)?;
    tensor.floats()
}

pub(super) fn load(
    options: ModelOptions,
    batch_config: Option<BatchConfig>,
    raw: Value,
) -> Result<Qwen35> {
    let start = Instant::now();
    crate::model::registry::require(&raw)?;
    let config = Config::parse(&raw)?;
    let moe = config.moe();
    ensure!(
        moe.is_none() || options.prefill_ubatches == 1,
        "MoE checkpoints require --prefill-ubatches 1"
    );
    let expert_slots = moe
        .map(|m| options.experts.slots(m.experts, m.top_k))
        .transpose()?
        .unwrap_or(0);
    if options.experts.storage == crate::model::experts::Storage::Stream
        && let Some(m) = moe
    {
        eprintln!(
            "expert cache: {}% -> {expert_slots}/{} routed experts per layer ({:.3}% effective)",
            options.experts.cache_percent,
            m.experts,
            100. * expert_slots as f64 / m.experts as f64
        );
    }
    config.validate_context(options.context)?;
    ensure!(
        options.chunk > 0 && options.chunk <= options.context,
        "invalid Qwen3.5 chunk size"
    );
    ensure!(
        config.head_dim.is_multiple_of(32) && config.num_key_value_heads <= 32,
        "Qwen3.5 native attention requires D divisible by 32 and Hkv<=32"
    );
    let cpu = Cpu::new(options.threads)?;
    let mut quant_config = raw.clone();
    quant_config["quantization_config"] = config.quantization.clone().unwrap_or(Value::Null);
    let loader = Arc::new(QuantLoader::open(&options.path, &quant_config)?);
    let grouped_mask = [1, 3, 7].contains(&options.npu_mask);
    let grouped = config
        .layers
        .iter()
        .enumerate()
        .map(|(layer, _)| {
            let Some((m, _)) = config.routed_layer(layer) else {
                return Ok(false);
            };
            if matches!(m.layout, ExpertLayout::Stacked) {
                return Ok(true);
            }
            if crate::npu::Moe::packing_revision(config.hidden_size, m.intermediate).is_none()
                || (!grouped_mask && options.experts.cache.is_none())
            {
                return Ok(false);
            }
            let prefix = format!("{}.layers.{layer}.mlp.experts", config.text_prefix);
            for expert in 0..m.experts {
                for proj in ["gate_proj", "up_proj", "down_proj"] {
                    let name = format!("{prefix}.{expert}.{proj}");
                    if !loader.quantized(&name) || loader.bits(&name)? != 4 {
                        return Ok(false);
                    }
                }
            }
            Ok(true)
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        !grouped.contains(&true) || grouped_mask,
        "grouped MoE requires NPU mask 1/3/7"
    );
    let expert_store = if let (Some(m), Some(directory)) = (moe, &options.experts.cache) {
        ensure!(
            grouped[m.dense_layers..].iter().all(|&g| g),
            "--expert-store requires W4A8 routed expert projections and grouped MoE dimensions in every routed layer"
        );
        Some(crate::model::experts::prepare::open(
            directory,
            crate::model::experts::store::Geometry::w4(
                config.layers.len() - m.dense_layers,
                m.experts,
                config.hidden_size,
                m.intermediate,
            )?,
            &options,
            || loader.source_stamps(),
            |record, expert| {
                let layer = record + m.dense_layers;
                let result = cpu.pool.install(|| {
                    loader.expert(
                        &format!("{}.layers.{layer}.mlp.experts", config.text_prefix),
                        expert,
                        config.hidden_size,
                        m.intermediate,
                    )
                })?;
                if expert + 1 == m.experts {
                    loader.store.release_pages()?;
                }
                Ok(result)
            },
        )?)
    } else {
        None
    };
    let paging = if options.experts.storage == crate::model::experts::Storage::Stream {
        let store = expert_store.as_ref().ok_or_else(|| {
            anyhow::anyhow!("streaming requires a MoE checkpoint and --expert-store")
        })?;
        let paging =
            crate::model::experts::paged::Paging::new(&options, store.clone(), expert_slots)?;
        if let Some(m) = moe {
            paging.set_top_k(m.top_k);
        }
        Some(paging)
    } else {
        None
    };
    let prefix = config.text_prefix;
    let embedding = loader.store.get(&format!("{prefix}.embed_tokens.weight"))?;
    embedding.require_shape(&[config.vocab_size, config.hidden_size], "embedding")?;
    ensure!(
        embedding.floating(),
        "Qwen3.5 embedding must be BF16/F16/F32"
    );
    let final_norm = vector(
        &loader,
        &format!("{prefix}.norm.weight"),
        config.hidden_size,
    )?;
    let scale = (config.head_dim as f32).sqrt().recip();
    let kv_bytes = crate::model::batch::kv_budget(
        &options,
        batch_config,
        (
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            scale,
        ),
    )?;
    let mut device_options = options.clone();
    if let Some(batch) = batch_config
        && moe.is_some()
    {
        // Grouped expert GEMMs consume the combined rows. Individual mixer
        // spans are still bounded by the configured prompt ubatch.
        device_options.chunk = device_options.chunk.max(batch.max_rows);
    }
    let mut backends = vec![Backend::new(&device_options, 15)?];
    let mut reserved_bytes = 0;
    let mut staging_reserved = false;
    let mut pending = Vec::with_capacity(config.layers.len());
    let slots = batch_config.map_or(1, |config| config.slots);
    let mut mixers: Vec<Vec<LayerSeqState>> = (0..slots)
        .map(|_| Vec::with_capacity(config.layers.len()))
        .collect();
    for (i, kind) in config.layers.iter().enumerate() {
        let p = format!("{prefix}.layers.{i}");
        let h = config.hidden_size;
        let f = config.intermediate_size;
        let q = config.num_attention_heads * config.head_dim;
        let kv = config.num_key_value_heads * config.head_dim;
        let (mut inputs, out, out_k) = match kind {
            LayerType::LinearAttention => {
                let gdn = config.gdn.expect("recurrent mixer dimensions");
                (
                    vec![
                        (format!("{p}.linear_attn.in_proj_qkv"), gdn.conv_width()),
                        (format!("{p}.linear_attn.in_proj_z"), gdn.value_width()),
                        (format!("{p}.linear_attn.in_proj_a"), gdn.value_heads()),
                        (format!("{p}.linear_attn.in_proj_b"), gdn.value_heads()),
                    ],
                    format!("{p}.linear_attn.out_proj"),
                    gdn.value_width(),
                )
            }
            LayerType::FullAttention => (
                vec![
                    (format!("{p}.self_attn.q_proj"), 2 * q),
                    (format!("{p}.self_attn.k_proj"), kv),
                    (format!("{p}.self_attn.v_proj"), kv),
                ],
                format!("{p}.self_attn.o_proj"),
                q,
            ),
        };
        let gates = if *kind == LayerType::LinearAttention {
            let gates = cpu
                .pool
                .install(|| super::gates::Gates::load(&loader, &inputs, h))?;
            if gates.is_some() {
                inputs.truncate(2);
            }
            gates.map(Box::new)
        } else {
            None
        };
        let gu = vec![
            (format!("{p}.mlp.gate_proj"), f),
            (format!("{p}.mlp.up_proj"), f),
        ];
        let down = format!("{p}.mlp.down_proj");
        let mut estimate = 0usize;
        let routed = config.routed_layer(i);
        let dense = routed.is_none();
        let mut account = |name: &str, n: usize, k: usize| -> Result<()> {
            if loader.quantized(name) {
                let bits = loader.bits(name)? as usize;
                estimate += n.div_ceil(64) * 64 * k.div_ceil(32) * 32 * bits / 8 + n * 8 + 65536;
            }
            Ok(())
        };
        for (name, n) in inputs.iter().chain(gu.iter().filter(|_| dense)) {
            account(name, *n, h)?;
        }
        account(&out, h, out_k)?;
        if dense {
            account(&down, h, f)?;
        }
        if let Some((m, _)) = routed {
            let shared = format!("{p}.mlp.{}", m.layout.shared_name());
            let f = m.shared_intermediate;
            if matches!(m.layout, ExpertLayout::Individual) {
                account(&format!("{shared}.gate_proj"), f, h)?;
                account(&format!("{shared}.up_proj"), f, h)?;
                account(&format!("{shared}.down_proj"), h, f)?;
            }
            let f = m.intermediate;
            if grouped[i] {
                let experts = if paging.is_some() {
                    expert_slots
                } else {
                    m.experts
                };
                estimate += experts * (h * f * 3 / 2 + h * 4);
                if matches!(m.layout, ExpertLayout::Stacked) {
                    estimate += h * m.shared_intermediate * 3;
                }
            } else if config.quantization.is_some() {
                for id in 0..m.experts {
                    let expert = format!("{p}.mlp.experts.{id}");
                    account(&format!("{expert}.gate_proj"), f, h)?;
                    account(&format!("{expert}.up_proj"), f, h)?;
                    account(&format!("{expert}.down_proj"), h, f)?;
                }
            }
        }
        let kv = if *kind == LayerType::FullAttention {
            kv_bytes
        } else {
            0
        };
        // Resident MoE needs four expert layers per domain to fit the target
        // and draft into the available domains. Its CPU GDN and small shared
        // FFN leave 256 MiB of the 2 GiB IOVA range for workspaces/alignment.
        // Dense and streamed models retain the larger workspace reserve.
        let budget = if routed.is_some() && paging.is_none() {
            (2usize << 30) - (256 << 20)
        } else {
            1usize << 30
        };
        let staging = if paging.is_some() && options.experts.prefetch {
            routed.map_or(0, |(m, _)| {
                crate::model::experts::paged::STAGING_SLOTS * (h * m.intermediate * 3 / 2 + h * 4)
            })
        } else {
            0
        };
        ensure!(
            estimate + kv + staging < budget,
            "Qwen3.5 layer {i} exceeds IOMMU domain budget: weights={estimate}, KV={kv}, staging={staging}, budget={budget}"
        );
        if reserved_bytes + estimate + kv + if staging_reserved { 0 } else { staging } > budget {
            ensure!(
                backends.len() < 15,
                "no IOMMU domain for Qwen3.5 layer {i}: weights={estimate}, KV={kv}, budget={budget}"
            );
            backends.push(Backend::new(&device_options, 15 - backends.len() as u32)?);
            ensure!(
                paging.is_none() || backends.len() < 13,
                "no IOMMU domain for cold expert staging"
            );
            reserved_bytes = 0;
            staging_reserved = false;
        }
        let backend = backends.last().unwrap();
        let mixer = match kind {
            LayerType::LinearAttention => {
                let gdn = config.gdn.expect("recurrent mixer dimensions");
                let name = format!("{p}.linear_attn");
                let conv = loader.store.get(&format!("{name}.conv1d.weight"))?;
                conv.require_shape(&[gdn.conv_width(), 1, config.conv_kernel], "GDN conv1d")?;
                let weights = MixerWeights::new(
                    gdn,
                    config.conv_kernel,
                    conv.floats()?,
                    vector(&loader, &format!("{name}.A_log"), gdn.value_heads())?,
                    vector(&loader, &format!("{name}.dt_bias"), gdn.value_heads())?,
                    vector(&loader, &format!("{name}.norm.weight"), gdn.value_dim())?,
                    config.epsilon,
                )?;
                for seq in &mut mixers {
                    let verify = if batch_config.is_some() {
                        1
                    } else {
                        8.max(options.speculation.window() + 1)
                    };
                    seq.push(LayerSeqState::Recurrent(Box::new(LayerState::new(
                        gdn,
                        config.conv_kernel,
                        verify,
                    )?)));
                }
                DecoderMixer::Recurrent(weights, gates)
            }
            LayerType::FullAttention => {
                // Reserve all large KV ranges before loading any projection
                // weights/plans into these domains.
                let (qh, kh, d) = (
                    config.num_attention_heads,
                    config.num_key_value_heads,
                    config.head_dim,
                );
                for (slot, seq) in mixers.iter_mut().enumerate() {
                    let cache = if let Some(batch_config) = batch_config {
                        batch::reserve_cache(
                            backend,
                            batch_config,
                            options.attention_tile,
                            slot,
                            i,
                            (qh, kh, d, scale),
                        )?
                    } else {
                        let cache = backend.attention(qh, kh, d, scale)?;
                        cache.reserve(options.context)?;
                        cache
                    };
                    seq.push(LayerSeqState::Attention(cache));
                }
                if !config.qk_norm {
                    DecoderMixer::Attention { norms: None }
                } else {
                    DecoderMixer::Attention {
                        norms: Some((
                            vector(
                                &loader,
                                &format!("{p}.self_attn.q_norm.weight"),
                                config.head_dim,
                            )?,
                            vector(
                                &loader,
                                &format!("{p}.self_attn.k_norm.weight"),
                                config.head_dim,
                            )?,
                        )),
                    }
                }
            }
        };
        if !staging_reserved && staging > 0 {
            reserved_bytes += staging;
            staging_reserved = true;
        }
        reserved_bytes += estimate + kv;
        pending.push((
            p,
            inputs,
            out,
            out_k,
            gu,
            down,
            mixer,
            backends.len() - 1,
            *kind,
        ));
    }
    let mut layers = Vec::with_capacity(config.layers.len());
    for (i, (p, inputs, out, out_k, gu, down, mixer, domain, kind)) in
        pending.into_iter().enumerate()
    {
        let backend = &backends[domain];
        let h = config.hidden_size;
        let f = config.intermediate_size;
        layers.push(Layer {
            input_norm: vector(&loader, &format!("{p}.input_layernorm.weight"), h)?,
            post_norm: vector(&loader, &format!("{p}.post_attention_layernorm.weight"), h)?,
            inputs: Projection::load(backend, &loader, &cpu, inputs, h)?,
            output: Linear::load(backend, &loader, &cpu, &out, h, out_k)?,
            ffn: if config.routed_layer(i).is_some() {
                FeedForward::Routed(Box::new(super::moe::Routed::load(
                    backend,
                    &loader,
                    &cpu,
                    &config,
                    &p,
                    i,
                    super::moe::Storage {
                        options: &options,
                        store: expert_store.as_ref(),
                        paging: paging.as_ref(),
                        grouped: grouped[i],
                    },
                )?))
            } else {
                FeedForward::Dense {
                    gate_up: Projection::load(backend, &loader, &cpu, gu, h)?,
                    down: Linear::load(backend, &loader, &cpu, &down, h, f)?,
                }
            },
            mixer,
        });
        eprintln!(
            "loaded {} layer {}/{} ({kind:?})",
            raw["model_type"].as_str().unwrap(),
            i + 1,
            config.layers.len()
        );
    }
    let head = head::load(
        &options,
        15 - backends.len() as u32,
        &loader,
        &cpu,
        &embedding,
        config.tie_word_embeddings,
    )?;
    let mut work = Buffers::new(&config, batch_config.map_or(options.chunk, |c| c.max_rows));
    if moe.is_none()
        && config
            .gdn
            .is_some_and(|gdn| crate::npu::GatedDelta::supports(gdn, config.conv_kernel))
    {
        work.recurrent =
            crate::layers::gated_delta::Scratch::with_npu(backends.last().unwrap().clone());
    }
    let secondary = if options.prefill_ubatches == 2 {
        Some(crate::npu::ExecutionLane::new(&backends)?)
    } else {
        None
    };
    let secondary_work = secondary.as_ref().map(|lane| {
        let mut work = Buffers::new(&config, batch_config.map_or(options.chunk, |c| c.max_rows));
        if config
            .gdn
            .is_some_and(|gdn| crate::npu::GatedDelta::supports(gdn, config.conv_kernel))
        {
            work.recurrent = crate::layers::gated_delta::Scratch::with_npu(
                lane.backend(backends.last().unwrap()),
            );
        }
        work
    });
    let secondary_features = secondary
        .as_ref()
        .map(|_| super::features::Features::default());
    let info = ModelInfo {
        id: options
            .path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
        architecture: raw["model_type"].as_str().unwrap_or("qwen3_5").into(),
        context: options.context,
        vocab_size: config.vocab_size,
        eos_tokens: crate::model::metadata::eos_tokens(
            &options.path,
            &config.eos_tokens,
            config.vocab_size,
        )?,
    };
    let mtp_available =
        loader.store.contains("mtp.fc.weight") || loader.store.contains("mtp.fc.weight_packed");
    let trace = Trace::from_environment()?;
    let load_ms = start.elapsed().as_secs_f64() * 1000.0;
    let phases = super::timings::Timings::with_timeline(
        paging
            .as_ref()
            .map_or_else(Default::default, |p| p.timeline()),
    );
    let prefix_cache = super::cache::PrefixCache::new(options.checkpoints);
    let reserved = options.context.div_ceil(32) * 32;
    let workspaces = crate::model::workspace::Workspaces::for_generation(
        !options.tune_search
            && matches!(
                options.speculation.kind,
                crate::model::SpeculativeType::None | crate::model::SpeculativeType::DraftMtp
            ),
    )?;
    let states: Vec<_> = mixers
        .into_iter()
        .map(|mixers| SeqState {
            mixers: mixers.into(),
            position: 0,
            next_rope_position: 0,
            reserved,
        })
        .collect();
    let checkpoints = batch::ssm_pool::SsmCheckpointPool::new(
        &states[0],
        batch_config.map_or(0, |b| b.ssm_checkpoints),
    )?;
    let sequences = SeqPool::with_checkpoints(
        states,
        options.context,
        options.attention_tile,
        batch_config,
        checkpoints,
    );
    let logits = Vec::with_capacity(batch_config.map_or(0, |c| c.slots * info.vocab_size));
    #[cfg(feature = "vision-encoder")]
    let vision_config = crate::vision::VisionFamily::from_config(&raw)
        .filter(|family| loader.store.contains(family.patch_weight()))
        .map(|_| raw);
    #[cfg(not(feature = "vision-encoder"))]
    let vision_config = None;
    Ok(Qwen35 {
        options,
        info,
        loader,
        backends,
        weights: Weights {
            config,
            cpu,
            layers: layers.into(),
            paging,
            embedding,
            final_norm,
            head,
            trace,
        },
        work,
        secondary,
        secondary_work,
        dual_groups: 0,
        sequences,
        logits,
        load_ms,
        forward_ms: 0.0,
        head_ms: 0.0,
        phases,
        mtp_available,
        vision_config,
        #[cfg(feature = "vision-encoder")]
        vision: None,
        round: None,
        mtp: None,
        features: Default::default(),
        secondary_features,
        dflash: None,
        workspaces,
        prefix_cache,
    })
}
