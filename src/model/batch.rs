//! Fixed sequence slots and the model-facing step contract.
use super::{ModelInfo, ModelOptions, SpeculativeType};
use crate::input::{PreparedInput, RowIdentity};
use crate::npu::{self, Attention, Backend};
mod kv_pool;
pub(super) mod ssm_pool;
use crate::vision::PreparedImage;
use anyhow::{Context, Result, ensure};
pub(crate) use kv_pool::BlockHash;
use kv_pool::{BlockId, KvBlockManager};
use serde_json::{Value, json};
use std::sync::{Arc, atomic::AtomicBool};
use std::{collections::BTreeMap, ops::Range, time::Instant};

#[derive(Clone, Copy, Debug)]
pub struct BatchConfig {
    pub slots: usize,
    pub max_rows: usize,
    pub kv_pool_tokens: usize,
    pub ssm_checkpoints: usize,
}

impl BatchConfig {
    pub fn validate(self, options: &ModelOptions) -> Result<()> {
        ensure!(
            (2..=self.max_rows).contains(&self.slots) && self.max_rows <= 256,
            "batch mode requires 2 <= parallel <= ubatch-size <= 256"
        );
        ensure!(
            options.prefill_ubatches == 1,
            "batch mode requires prefill-ubatches=1"
        );
        ensure!(
            options.speculation.kind == SpeculativeType::None,
            "batch mode requires spec-type=none"
        );
        ensure!(options.context > 0, "ctx-size must be positive");
        ensure!(
            self.kv_pool_tokens > 0
                && matches!(options.attention_tile, 128 | 256 | 512)
                && self.kv_pool_tokens.is_multiple_of(options.attention_tile),
            "kv-pool-tokens must be a positive multiple of the attention tile (128, 256 or 512)"
        );
        ensure!(
            self.kv_pool_tokens <= i32::MAX as usize,
            "kv-pool-tokens exceeds the supported range"
        );
        Ok(())
    }

    pub fn decoder_buckets(self) -> Vec<usize> {
        // Any prompt tail can share a step with decode, so keep each reachable bucket.
        buckets(self.max_rows)
    }

    pub fn head_buckets(self) -> Vec<usize> {
        buckets(self.slots)
    }
}

fn buckets(max_rows: usize) -> Vec<usize> {
    let mut shapes: Vec<_> = (1..=max_rows)
        .map(|rows| npu::bucket(rows).unwrap())
        .collect();
    shapes.dedup();
    shapes
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SeqId {
    pub slot: u16,
    pub generation: u32,
}

pub struct EmbeddedSlice<'a> {
    pub row_offset: usize,
    pub rows: usize,
    pub image_id: [u8; 32],
    pub image_token_offset: usize,
    pub values: &'a [f32],
}

pub struct Span<'a> {
    pub seq: SeqId,
    pub start: usize,
    pub tokens: &'a [u32],
    pub positions: &'a [[usize; 3]],
    pub embeddings: &'a [EmbeddedSlice<'a>],
    pub logits: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct AdmitPreview {
    pub hit_pages: usize,
    /// Free blocks needed to fit the complete known input, including dormant hits.
    pub required_blocks: usize,
    /// Free blocks consumed immediately by admission (dormant hits + first private page).
    pub immediate_blocks: usize,
}

impl AdmitPreview {
    pub(super) fn new(hit_pages: usize, dormant_hits: usize, input_pages: usize) -> Self {
        Self {
            hit_pages,
            required_blocks: dormant_hits + input_pages.saturating_sub(hit_pages).max(1),
            immediate_blocks: dormant_hits + 1,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AdmittedSlot {
    pub seq: SeqId,
    pub cached_tokens: usize,
    pub next_capture_at: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
pub struct BatchCapabilities {
    pub max_slots: usize,
    pub max_rows: usize,
    pub max_span_rows: usize,
    pub page_size: usize,
    pub kv_pool_tokens: usize,
    pub vision: bool,
}

#[derive(Debug)]
pub enum StepError {
    Rejected(anyhow::Error),
    Reservation(SeqId, anyhow::Error),
    Device(anyhow::Error),
}

pub struct StepOutput<'a> {
    pub rows: usize,
    pub bucket: usize,
    pub next_capture_at: Vec<(SeqId, Option<usize>)>,
    sequences: Vec<SeqId>,
    logits: &'a [f32],
    vocab_size: usize,
}

impl<'a> StepOutput<'a> {
    pub fn new(
        rows: usize,
        sequences: Vec<SeqId>,
        logits: &'a [f32],
        vocab_size: usize,
    ) -> Result<Self> {
        let bucket = Self::validate(rows, sequences.len(), logits, vocab_size)?;
        Ok(Self {
            rows,
            bucket,
            next_capture_at: Vec::new(),
            sequences,
            logits,
            vocab_size,
        })
    }

    fn validate(rows: usize, sequences: usize, logits: &[f32], vocab_size: usize) -> Result<usize> {
        let bucket = npu::bucket(rows).context("invalid model step size")?;
        ensure!(
            vocab_size > 0 && sequences.checked_mul(vocab_size) == Some(logits.len()),
            "batched logits do not match the selected sequences"
        );
        ensure!(
            logits.iter().all(|value| value.is_finite()),
            "nonfinite batched logits"
        );
        Ok(bucket)
    }

    pub fn logits_rows(&self) -> impl Iterator<Item = (SeqId, &[f32])> + '_ {
        self.sequences
            .iter()
            .copied()
            .zip(self.logits.chunks_exact(self.vocab_size))
    }
}

/// Immutable lookup material for one waiting history. A disabled cache needs
/// only the row count for capacity planning.
pub struct AdmissionInput {
    tokens: usize,
    page_size: usize,
    hashes: Option<Vec<BlockHash>>,
}

impl AdmissionInput {
    pub fn token_count(&self) -> usize {
        self.tokens
    }

    pub fn new(input: &PreparedInput, page_size: usize, enabled: bool) -> Self {
        Self::from_rows(input.tokens.len(), page_size, enabled, |i| input.row(i))
    }

    fn from_rows(
        tokens: usize,
        page_size: usize,
        enabled: bool,
        row: impl Fn(usize) -> RowIdentity,
    ) -> Self {
        let hashes = enabled.then(|| {
            let mut hashes = Vec::with_capacity(tokens / page_size);
            for page in 0..tokens / page_size {
                let mut digest = kv_pool::PageHasher::new(hashes.last().copied(), page_size);
                for i in page * page_size..(page + 1) * page_size {
                    let r = row(i);
                    digest.append(r.token, r.position, r.image);
                }
                hashes.push(digest.finish());
            }
            hashes
        });
        Self {
            tokens,
            page_size,
            hashes,
        }
    }
}

#[derive(Debug)]
pub enum AdmitError {
    Request(anyhow::Error),
    Worker(anyhow::Error),
}

impl std::fmt::Display for AdmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Request(e) | Self::Worker(e) => write!(f, "{e:#}"),
        }
    }
}
impl std::error::Error for AdmitError {}

pub trait BatchModel {
    fn encode_image(&mut self, _image: &PreparedImage, _cancel: &AtomicBool) -> Result<Arc<[f32]>> {
        anyhow::bail!("batch model does not support images")
    }
    fn info(&self) -> &ModelInfo;
    fn capabilities(&self) -> BatchCapabilities;
    fn kv_free_blocks(&self) -> usize;
    fn prepare_admission(&self, input: &PreparedInput, enabled: bool) -> AdmissionInput {
        AdmissionInput::new(input, self.capabilities().page_size, enabled)
    }
    fn preview_admit(&self, input: &AdmissionInput) -> AdmitPreview;
    fn admit(&mut self, input: &AdmissionInput) -> Result<Option<AdmittedSlot>, AdmitError>;
    /// Each end position is exclusive and measured in tokens.
    fn step_blocks_needed(&self, spans: &[(SeqId, usize)]) -> usize;
    fn execute_step(&mut self, spans: &[Span<'_>]) -> StepResult<StepOutput<'_>>;
    fn release(&mut self, seq: SeqId) -> Result<()>;
    fn stats(&self) -> Value;
}

pub(super) type StepResult<T> = std::result::Result<T, StepError>;

pub(super) struct PlacedSpan<'a, 'input> {
    pub span: &'a Span<'input>,
    pub rows: Range<usize>,
    slot: usize,
}

pub(super) struct StepLayout<'a, 'input> {
    pub spans: Vec<PlacedSpan<'a, 'input>>,
    pub rows: usize,
}

impl<'a, 'input> StepLayout<'a, 'input> {
    pub fn head_rows(&self) -> impl Iterator<Item = &PlacedSpan<'a, 'input>> {
        self.spans.iter().filter(|placed| placed.span.logits)
    }
}

pub(super) mod runtime;

pub(super) fn prepare(
    config: BatchConfig,
    backends: &[Backend],
    head: Option<&Backend>,
) -> Result<()> {
    for backend in backends {
        for rows in config.decoder_buckets() {
            backend.prepare(rows).with_context(|| {
                format!(
                    "prepare batch M={rows} in IOMMU domain {}",
                    backend.domain_id()
                )
            })?;
        }
        backend.prepare_batch_padding(config.max_rows)?;
    }
    if let Some(backend) = head {
        for rows in config.head_buckets() {
            backend.prepare(rows).with_context(|| {
                format!(
                    "prepare batch head M={rows} in IOMMU domain {}",
                    backend.domain_id()
                )
            })?;
        }
        backend.prepare_batch_padding(config.slots)?;
    }
    Ok(())
}

pub(super) fn kv_tail_budget(options: &ModelOptions, kh: usize, dimension: usize) -> usize {
    let rows = (options.context.div_ceil(32) * 32).min(options.attention_tile - 32);
    rows * kh * (dimension + 32) * 2
}

pub(super) fn kv_budget(
    options: &ModelOptions,
    config: Option<BatchConfig>,
    geometry: (usize, usize, usize, f32),
) -> Result<usize> {
    let (qh, kh, d, scale) = geometry;
    let Some(config) = config else {
        return Ok(Backend::attention_cache_bytes(options, qh, kh, d, scale)? as usize);
    };
    let payload = config.kv_pool_tokens * kh * (2 * d + 32) * 2;
    Ok(payload + kv_tail_budget(options, kh, d) * config.slots)
}

pub(super) fn reserve_cache(
    backend: &Backend,
    config: BatchConfig,
    tile: usize,
    slot: usize,
    layer: usize,
    geometry: (usize, usize, usize, f32),
) -> Result<Attention> {
    let (qh, kh, dimension, scale) = geometry;
    let pages = if slot == 0 {
        config.kv_pool_tokens / tile
    } else {
        0
    };
    let cache = backend.pooled_attention(qh, kh, dimension, scale, pages, config.kv_pool_tokens);
    cache.with_context(|| {
        format!(
            "reserve KV for slot {slot}, layer {layer}, IOMMU domain {}",
            backend.domain_id()
        )
    })
}

pub(super) fn memory_stats(
    mut stats: Value,
    slots: impl IntoIterator<Item = (Vec<(u32, u64, u64)>, usize)>,
    reset_stats: Value,
    backends: &[Backend],
) -> Value {
    let mut domain_kv = BTreeMap::<u32, u64>::new();
    let mut sequences = Vec::new();
    for (caches, state_bytes) in slots {
        let mut kv_bytes = 0;
        let mut kv_cpu_bytes = 0;
        for (domain, bytes, cpu_bytes) in caches {
            kv_bytes += bytes;
            kv_cpu_bytes += cpu_bytes;
            *domain_kv.entry(domain).or_default() += bytes;
        }
        sequences.push(json!({"kv_payload_bytes": kv_bytes,
            "kv_cpu_metadata_bytes_estimate": kv_cpu_bytes, "recurrent_state_bytes": state_bytes}));
    }
    let mut pool_bytes = 0;
    if let Some(domains) = stats["domains"].as_array_mut() {
        for domain in domains {
            let id = domain["iommu_domain_id"].as_u64().unwrap() as u32;
            let mut kv = domain_kv.get(&id).copied().unwrap_or_default();
            let mut unallocated_kv = 0;
            if let Some(pool) = backends
                .iter()
                .find(|b| b.domain_id() == id)
                .and_then(Backend::kv_pool_info)
            {
                let capacity_bytes = pool.max_pages * pool.page_bytes;
                unallocated_kv = capacity_bytes.saturating_sub(pool.allocated_bytes);
                pool_bytes += pool.allocated_bytes;
                kv += pool.allocated_bytes;
                domain["kv_pool"] = json!({
                    "max_pages": pool.max_pages, "allocated_pages": pool.allocated_pages,
                    "free_pages": pool.free_pages, "allocated_bytes": pool.allocated_bytes,
                    "capacity_bytes": capacity_bytes,
                    "iommu_domain_id": id,
                });
            }
            let known = kv
                + domain["weight_payload_bytes"].as_u64().unwrap_or_default()
                + domain["linear_device_workspace_bytes"]
                    .as_u64()
                    .unwrap_or_default()
                + domain["attention_device_workspace_bytes_estimate"]
                    .as_u64()
                    .unwrap_or_default();
            let limit = 2u64 << 30;
            domain["kv_payload_bytes"] = json!(kv);
            domain["known_device_payload_bytes"] = json!(known);
            domain["iova_budget_bytes"] = json!(limit);
            domain["iova_headroom_estimate_bytes"] =
                json!(limit.saturating_sub(known + unallocated_kv));
        }
    }
    for key in [
        "kv_payload_bytes",
        "kv_cpu_metadata_bytes_estimate",
        "recurrent_state_bytes",
    ] {
        stats[key] = json!(
            sequences
                .iter()
                .map(|s| s[key].as_u64().unwrap())
                .sum::<u64>()
        );
    }
    stats["kv_payload_bytes"] =
        json!(stats["kv_payload_bytes"].as_u64().unwrap_or_default() + pool_bytes);
    stats["slots"] = json!(sequences);
    stats["slot_reset"] = reset_stats;
    stats
}

pub fn load(mut options: ModelOptions, config: BatchConfig) -> Result<Box<dyn BatchModel>> {
    config.validate(&options)?;
    let raw: Value = serde_json::from_slice(&std::fs::read(options.path.join("config.json"))?)?;
    super::registry::require(&raw)?;
    ensure!(
        options.experts.storage != super::experts::Storage::Stream
            || matches!(
                raw["model_type"].as_str(),
                Some("qwen3_5_moe" | "qwen3_5_moe_text" | "minicpmv4_7")
            ),
        "expert streaming requires a supported MoE checkpoint"
    );
    npu::configure_cpu(&mut options)?;
    match raw["model_type"].as_str() {
        #[cfg(any(
            feature = "model-qwen3",
            feature = "model-llama",
            feature = "model-granite"
        ))]
        Some("qwen3" | "llama" | "granite") => {
            Ok(Box::new(super::dense::Dense::load_batch(options, config)?))
        }
        #[cfg(feature = "model-qwen35")]
        Some("qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen3_5_moe_text") => Ok(Box::new(
            super::qwen35::Qwen35::load_batch(options, config)?,
        )),
        #[cfg(feature = "model-minicpmv47")]
        Some("minicpmv4_7") => Ok(Box::new(super::qwen35::Qwen35::load_batch(
            options, config,
        )?)),
        _ => anyhow::bail!(
            "batch mode is unavailable for model type {}",
            raw["model_type"]
        ),
    }
}

pub(super) fn report(model: &dyn BatchModel) -> Result<()> {
    let stats = model.stats();
    eprintln!(
        "Batch startup: slots={}, total KV={} B, KV CPU metadata estimate={} B, recurrent state={} B",
        model.capabilities().max_slots,
        stats["kv_payload_bytes"],
        stats["kv_cpu_metadata_bytes_estimate"],
        stats["recurrent_state_bytes"],
    );
    let prefix = &stats["batch_prefix"];
    let domains = stats["domains"].as_array().unwrap();
    let capacity_bytes: u64 = domains
        .iter()
        .filter_map(|d| d["kv_pool"]["capacity_bytes"].as_u64())
        .sum();
    eprintln!(
        "  KV block pool: kv_pool_tokens={}, total_blocks={}, page_size={}, capacity={} B (lazy)",
        prefix["kv_pool_tokens"], prefix["total_blocks"], prefix["page_size"], capacity_bytes
    );
    if let Some(ssm) = prefix.get("ssm_pool") {
        eprintln!(
            "  SSM checkpoint pool: capacity={} slots ({} B/slot, max={} B, allocated={}, lazy)",
            ssm["total_slots"], ssm["slot_bytes"], ssm["capacity_bytes"], ssm["allocated_slots"]
        );
    }
    for (slot, bytes) in stats["slots"].as_array().unwrap().iter().enumerate() {
        eprintln!("  Slot {slot}: {bytes}");
    }
    for domain in domains {
        eprintln!(
            "  IOMMU domain {}: KV={} B, weights={} B, Linear work={} B, Attention work estimate={} B, IOVA budget={} B, estimated headroom={} B",
            domain["iommu_domain_id"],
            domain["kv_payload_bytes"],
            domain["weight_payload_bytes"],
            domain["linear_device_workspace_bytes"],
            domain["attention_device_workspace_bytes_estimate"],
            domain["iova_budget_bytes"],
            domain["iova_headroom_estimate_bytes"],
        );
        if let Some(pool) = domain.get("kv_pool") {
            eprintln!(
                "    KV pool capacity: {} pages ({} B), allocated: {} pages ({} B), slot tails: {} B",
                pool["max_pages"],
                pool["capacity_bytes"],
                pool["allocated_pages"],
                pool["allocated_bytes"],
                domain["kv_payload_bytes"].as_u64().unwrap()
                    - pool["allocated_bytes"].as_u64().unwrap(),
            );
        }
        ensure!(
            domain["iova_headroom_estimate_bytes"].as_u64().unwrap() > 0,
            "batch payload exceeds IOVA budget in domain {}",
            domain["iommu_domain_id"],
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests;
