use crate::model::ModelOptions;
use anyhow::{Context, Result, bail, ensure};
use half::f16;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::{CStr, CString, c_void},
    ops::Deref,
    ptr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

#[allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    dead_code
)]
mod ffi {
    include!(concat!(env!("OUT_DIR"), "/npu_bindings.rs"));

    #[repr(C)]
    pub struct rk_npu_rk3562_quant_b {
        _private: [u8; 0],
    }
    #[cfg(rknpu_soc_rk3562)]
    unsafe extern "C" {
        pub fn rk_npu_rk3562_quant_b_create(
            domain: *mut rk_npu_iommu_domain,
            n: i32,
            k: i32,
            weight_bits: i32,
            k_tile: i32,
            tile_n: i32,
        ) -> *mut rk_npu_rk3562_quant_b;
        pub fn rk_npu_rk3562_quant_b_upload(
            packed: *mut rk_npu_rk3562_quant_b,
            weights: *const i8,
        ) -> i32;
        pub fn rk_npu_rk3562_quant_b_free(packed: *mut rk_npu_rk3562_quant_b);
        pub fn rk_npu_rk3562_quant_f32_packed(
            domain: *mut rk_npu_iommu_domain,
            m: i32,
            n: i32,
            k: i32,
            weight_bits: i32,
            input: *const f32,
            input_scale: *const f32,
            packed: *const rk_npu_rk3562_quant_b,
            weight_scale: *const f32,
            output: *mut f32,
        ) -> i32;
        /// SwiGLU of a gate_up projection: `output` gets `m` rows of `n / 2`
        /// floats, each silu(gate) * up, equal to the output of
        /// `rk_npu_rk3562_quant_f32_packed` followed by the FP32 SwiGLU kernel.
        pub fn rk_npu_rk3562_quant_f32_packed_swiglu(
            domain: *mut rk_npu_iommu_domain,
            m: i32,
            n: i32,
            k: i32,
            weight_bits: i32,
            input: *const f32,
            input_scale: *const f32,
            packed: *const rk_npu_rk3562_quant_b,
            weight_scale: *const f32,
            output: *mut f32,
        ) -> i32;
    }

    // RK3562's GQA path is implemented by rknpu-ops' SoC-specific attention
    // entry points, not the RK3588-only experimental workspace API above.
    #[repr(C)]
    pub struct rk_npu_rk3562_kv_cache {
        _private: [u8; 0],
    }
    unsafe extern "C" {
        pub fn rk_npu_rk3562_kv_cache_create(
            domain: *mut rk_npu_iommu_domain,
            capacity: i32,
            kv_heads: i32,
            dim: i32,
        ) -> *mut rk_npu_rk3562_kv_cache;
        pub fn rk_npu_rk3562_kv_cache_free(cache: *mut rk_npu_rk3562_kv_cache);
        pub fn rk_npu_rk3562_kv_cache_load(
            cache: *mut rk_npu_rk3562_kv_cache,
            tokens: i32,
            k: *const u16,
            v: *const u16,
        ) -> i32;
        pub fn rk_npu_rk3562_kv_cache_append(
            cache: *mut rk_npu_rk3562_kv_cache,
            tokens: i32,
            k: *const u16,
            v: *const u16,
        ) -> i32;
        pub fn rk_npu_rk3562_kv_cache_truncate(
            cache: *mut rk_npu_rk3562_kv_cache,
            length: i32,
        ) -> i32;
        pub fn rk_npu_rk3562_kv_cache_length(cache: *const rk_npu_rk3562_kv_cache) -> i32;
        pub fn rk_npu_rk3562_kv_cache_capacity(cache: *const rk_npu_rk3562_kv_cache) -> i32;
        pub fn rk_npu_rk3562_kv_cache_reserve(
            cache: *mut rk_npu_rk3562_kv_cache,
            capacity: i32,
        ) -> i32;
        pub fn rk_npu_rk3562_kv_cache_append_run(
            cache: *mut rk_npu_rk3562_kv_cache,
            query_heads: i32,
            queries: i32,
            q: *const u16,
            tokens: i32,
            k: *const u16,
            v: *const u16,
            scale: f32,
            causal_offset: i32,
            mask: *const u8,
            output: *mut f32,
        ) -> i32;
    }

    // Temporary source-compatibility stubs: this upstream fork does not expose
    // paged KV pools/pages. The single-sequence path uses dynamic caches only.
    #[repr(C)]
    pub struct rk_npu_attention_f16_pool {
        _private: [u8; 0],
    }
    #[repr(C)]
    pub struct rk_npu_attention_f16_page {
        _private: [u8; 0],
    }
    #[repr(C)]
    #[derive(Default)]
    pub struct rk_npu_attention_f16_pool_info {
        pub max_pages: u64,
        pub allocated_pages: u64,
        pub free_pages: u64,
        pub allocated_bytes: u64,
        pub page_bytes: u64,
    }
    pub const RK_NPU_ATTENTION_F16_PAGED_KV: u32 = 1 << 31;
    pub unsafe extern "C" fn rk_npu_attention_f16_pool_create(
        _: *mut rk_npu_iommu_domain,
        _: *const rk_npu_attention_f16_config,
        out: *mut *mut rk_npu_attention_f16_pool,
    ) -> i32 {
        unsafe { *out = std::ptr::null_mut() };
        -1
    }
    pub unsafe extern "C" fn rk_npu_attention_f16_pool_free(_: *mut rk_npu_attention_f16_pool) {}
    pub unsafe extern "C" fn rk_npu_attention_f16_pool_add_capacity(
        _: *mut rk_npu_attention_f16_pool,
        _: u64,
    ) -> i32 {
        -1
    }
    pub unsafe extern "C" fn rk_npu_attention_f16_pool_get_info(
        _: *mut rk_npu_attention_f16_pool,
        _: *mut rk_npu_attention_f16_pool_info,
    ) -> i32 {
        -1
    }
    pub unsafe extern "C" fn rk_npu_attention_f16_cache_create_pooled(
        _: *mut rk_npu_attention_f16_pool,
        out: *mut *mut rk_npu_attention_f16_cache,
    ) -> i32 {
        unsafe { *out = std::ptr::null_mut() };
        -1
    }
    pub unsafe extern "C" fn rk_npu_attention_f16_page_seal(
        _: *mut rk_npu_attention_f16_cache,
        _: i32,
        out: *mut *mut rk_npu_attention_f16_page,
    ) -> i32 {
        unsafe { *out = std::ptr::null_mut() };
        -1
    }
    pub unsafe extern "C" fn rk_npu_attention_f16_page_free(_: *mut rk_npu_attention_f16_page) {}
    pub unsafe extern "C" fn rk_npu_attention_f16_cache_attach_pages(
        _: *mut rk_npu_attention_f16_cache,
        _: *const *const rk_npu_attention_f16_page,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe extern "C" fn rk_npu_attention_f16_cache_trim_reservation(
        _: *mut rk_npu_attention_f16_cache,
    ) -> i32 {
        -1
    }
}
pub(crate) use ffi::rk_npu_attention_f16_pool_info as KvPoolInfo;
use ffi::*;
mod attention;
pub use attention::{Attention, FullAttention};
pub(crate) use attention::{AttentionPage, PageSealNoMemory};
mod gated_delta;
pub use gated_delta::GatedDelta;
mod floating;
pub use floating::{Activation, FloatBackend, FloatLinear};
#[allow(
    dead_code,
    reason = "Execution lanes remain available in every model build."
)]
mod lane;
#[allow(
    unused_imports,
    reason = "The shared lane interface is independent of model selection."
)]
pub(crate) use lane::ExecutionLane;
#[cfg(test)]
mod compression_tests;
mod tf32;
pub use tf32::{Tf32Backend, Tf32Linear};
mod moe;
pub use moe::Moe;
pub(crate) use moe::{ImportBank, ImportTarget};
mod mla;
pub use mla::Mla;
mod policy;
#[cfg(test)]
mod vision_tests;

#[cfg(test)]
#[path = "npu/narrow_projection.rs"]
mod narrow_projection;

#[cfg(test)]
#[path = "npu/ubatch_probe.rs"]
mod ubatch_probe;

unsafe extern "C" {
    fn omp_set_dynamic(value: libc::c_int);
    fn omp_set_num_threads(value: libc::c_int);
}

pub fn configure_cpu(options: &mut ModelOptions) -> Result<()> {
    ensure!(
        (1..=4).contains(&options.threads),
        "threads must be within 1..4"
    );
    ensure!(
        (1..=256).contains(&options.chunk),
        "ubatch-size must be within 1..256"
    );
    ensure!(
        options.context > 0 && options.context <= (i32::MAX as usize - 31),
        "ctx-size must fit the native token count"
    );
    ensure!(
        [128, 256, 512, 1024, 2048, 4096].contains(&options.attention_tile),
        "attention tile must be 128/256/512/1024/2048/4096"
    );
    #[cfg(rknpu_soc_rk3562)]
    ensure!(
        options.npu_mask == 1,
        "RK3562 exposes one NPU core; use mask 1"
    );
    #[cfg(not(rknpu_soc_rk3562))]
    ensure!(
        [1, 2, 4, 3, 7].contains(&options.npu_mask),
        "NPU mask must be 1/2/4/3/7"
    );
    unsafe {
        let mut available: libc::cpu_set_t = std::mem::zeroed();
        ensure!(
            libc::sched_getaffinity(0, std::mem::size_of_val(&available), &mut available) == 0,
            "cannot read CPU affinity: {}",
            std::io::Error::last_os_error()
        );
        let mut mask = options.cpu_mask;
        if mask == 0 {
            for cpu in (4..8).chain(0..64) {
                if mask.count_ones() as usize == options.threads {
                    break;
                }
                if libc::CPU_ISSET(cpu, &available) {
                    mask |= 1u64 << cpu;
                }
            }
        }
        ensure!(
            mask.count_ones() as usize == options.threads,
            "CPU mask must contain exactly --threads available CPUs"
        );
        let mut selected: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut selected);
        for cpu in 0..64 {
            if mask & (1u64 << cpu) != 0 {
                ensure!(
                    libc::CPU_ISSET(cpu, &available),
                    "requested CPU {cpu} unavailable"
                );
                libc::CPU_SET(cpu, &mut selected);
            }
        }
        ensure!(
            libc::sched_setaffinity(0, std::mem::size_of_val(&selected), &selected) == 0,
            "cannot pin CPU workers: {}",
            std::io::Error::last_os_error()
        );
        options.cpu_mask = mask;
        omp_set_dynamic(0);
        omp_set_num_threads(options.threads as i32);
    }
    Ok(())
}

#[derive(Clone)]
pub struct QuantMatrix {
    pub bits: u32,
    pub k: usize,
    pub n: usize,
    pub codes: Vec<i8>,
    pub scales: Vec<f32>,
}
impl QuantMatrix {
    fn validate(&self) -> Result<()> {
        ensure!(
            [4, 8].contains(&self.bits),
            "linear weights must use 4 or 8 bits"
        );
        ensure!(
            self.k > 0 && self.n > 0 && self.k <= i32::MAX as usize && self.n <= i32::MAX as usize,
            "invalid linear dimensions"
        );
        ensure!(
            self.k.checked_mul(self.n) == Some(self.codes.len()) && self.scales.len() == self.n,
            "linear weight shape mismatch"
        );
        Ok(())
    }
}
pub type Reload = Box<dyn Fn() -> Result<QuantMatrix> + Send>;
type Key = (u32, usize, usize, usize);
type WorkKey = (Key, usize);

struct Handle<T> {
    raw: *mut T,
    free: unsafe extern "C" fn(*mut T),
}
// Native handles may move between callers. Mutable execution objects remain
// owned by one workspace mutex; only read-only weights and device identities
// are shared across lanes.
unsafe impl<T> Send for Handle<T> {}
unsafe impl Sync for Handle<rk_npu_ctx> {}
unsafe impl Sync for Handle<rk_npu_iommu_domain> {}
unsafe impl Sync for Handle<rk_npu_w4a8_weights> {}
unsafe impl Sync for Handle<rk_npu_f32i8f32_weights> {}
unsafe impl Sync for Handle<rk_npu_rk3562_quant_b> {}
unsafe impl Sync for Handle<rk_npu_w4a8_tuning_profile> {}
impl<T> Handle<T> {
    fn new(raw: *mut T, free: unsafe extern "C" fn(*mut T), name: &str) -> Result<Self> {
        ensure!(!raw.is_null(), "cannot allocate {name}");
        Ok(Self { raw, free })
    }
}
impl<T> Drop for Handle<T> {
    fn drop(&mut self) {
        unsafe { (self.free)(self.raw) };
    }
}
#[derive(Debug)]
pub(crate) struct DeviceFailure(String);
impl std::fmt::Display for DeviceFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for DeviceFailure {}

fn check(rc: i32, name: &str) -> Result<()> {
    if rc != 0 {
        let detail = unsafe { CStr::from_ptr(rk_npu_strerror(rc)) }.to_string_lossy();
        let message = format!("{name}: {detail} ({rc})");
        if matches!(rc, RK_NPU_ERR_OPEN | RK_NPU_ERR_SUBMIT) {
            return Err(DeviceFailure(message).into());
        }
        bail!(message);
    }
    Ok(())
}
fn check_cache_miss(rc: i32, name: &str) -> Result<()> {
    if rc == RK_NPU_ERR_CACHE_MISS {
        Ok(())
    } else {
        check(rc, name)
    }
}
pub(crate) fn bucket(rows: usize) -> Result<usize> {
    ensure!(
        (1..=256).contains(&rows),
        "linear batch must be within 1..256"
    );
    Ok(if rows <= 128 {
        rows.next_power_of_two()
    } else {
        rows.div_ceil(64) * 64
    })
}

struct Work {
    w4: Option<Handle<rk_npu_w4a8_workspace>>,
    w4_swiglu: Option<Handle<rk_npu_w4a8_workspace>>,
    w8: Option<Handle<rk_npu_matmul_workspace>>,
    bytes: u64,
}

#[derive(Default)]
struct IdlePrefill {
    linear: BTreeMap<WorkKey, Work>,
    gdn: Option<(usize, Handle<rk_npu_gdn_workspace>)>,
    tf32: tf32::Workspaces,
    floating: floating::Workspaces,
}

struct Domain {
    handle: Handle<rk_npu_iommu_domain>,
    idle: Mutex<Vec<IdlePrefill>>,
}

impl Domain {
    fn new(handle: Handle<rk_npu_iommu_domain>) -> Arc<Self> {
        let domain = Arc::new(Self {
            handle,
            idle: Mutex::new(vec![IdlePrefill::default()]),
        });
        // The Arc is stable, and all allocators for this native domain hold
        // a Backend (or are owned by one). The callback never locks a lane.
        unsafe {
            rk_npu_iommu_domain_set_reclaim(
                domain.raw,
                Some(Self::reclaim_idle),
                Arc::as_ptr(&domain).cast_mut().cast(),
            );
        }
        domain
    }

    unsafe extern "C" fn reclaim_idle(cookie: *mut c_void) {
        let domain = unsafe { &*cookie.cast::<Self>() };
        domain.discard_idle();
    }

    fn discard_idle(&self) {
        for lane in self.idle.lock().unwrap().iter_mut() {
            *lane = IdlePrefill::default();
        }
    }

    fn add_lane(&self) -> usize {
        let mut idle = self.idle.lock().unwrap();
        let lane = idle.len();
        idle.push(IdlePrefill::default());
        lane
    }
}

impl Deref for Domain {
    type Target = Handle<rk_npu_iommu_domain>;

    fn deref(&self) -> &Self::Target {
        &self.handle
    }
}

impl Drop for Domain {
    fn drop(&mut self) {
        unsafe { rk_npu_iommu_domain_set_reclaim(self.raw, None, ptr::null_mut()) };
        self.discard_idle();
    }
}

#[derive(Default)]
struct LinearPadding {
    input: Vec<f32>,
    output: Vec<f32>,
}

impl LinearPadding {
    fn grow(&mut self, input: usize, output: usize) {
        if self.input.len() < input {
            self.input.resize(input, 0.0);
        }
        if self.output.len() < output {
            self.output.resize(output, 0.0);
        }
    }

    fn bytes(&self) -> u64 {
        (self.input.capacity() + self.output.capacity()) as u64 * 4
    }
}
struct AttentionWork {
    workspace: Handle<rk_npu_attention_f16_workspace>,
    config: rk_npu_attention_f16_config,
    active_core_mask: u32,
    q: Vec<u16>,
    k: Vec<u16>,
    v: Vec<u16>,
    output: Vec<f32>,
    output_half: Vec<u16>,
}
impl AttentionWork {
    fn new(
        domain: *mut rk_npu_iommu_domain,
        config: rk_npu_attention_f16_config,
        kv_rows: usize,
    ) -> Result<Self> {
        let mut sizes = rk_npu_attention_f16_sizes::default();
        check(
            unsafe {
                rk_npu_attention_f16_query(
                    &config,
                    config.initial_capacity,
                    config.max_query_rows,
                    config.initial_capacity,
                    &mut sizes,
                )
            },
            "query native Attention sizes",
        )?;
        let mut raw = ptr::null_mut();
        check(
            unsafe { rk_npu_attention_f16_prepare(domain, &config, &mut raw) },
            "prepare native Attention",
        )?;
        let query_elements =
            config.query_heads as usize * config.max_query_rows as usize * config.head_dim as usize;
        let kv_elements = config.kv_heads as usize * kv_rows * config.head_dim as usize;
        Ok(Self {
            workspace: Handle::new(
                raw,
                rk_npu_attention_f16_workspace_free,
                "attention workspace",
            )?,
            config,
            active_core_mask: sizes.active_core_mask,
            q: vec![0; query_elements],
            k: vec![0; kv_elements],
            v: vec![0; kv_elements],
            output: vec![0.0; query_elements],
            output_half: Vec::new(),
        })
    }
}
struct Material {
    matrix: QuantMatrix,
    reload: Option<Reload>,
    profile: Option<Arc<Handle<rk_npu_w4a8_tuning_profile>>>,
}
struct BackendInner {
    work: BTreeMap<WorkKey, Work>,
    padding: LinearPadding,
    moe_work: BTreeMap<moe::Key, moe::Work>,
    attention: Option<AttentionWork>,
    kv_pool: Option<Handle<rk_npu_attention_f16_pool>>,
    material: BTreeMap<Key, Material>,
    w8_partitions: BTreeMap<(usize, usize), usize>,
    w8_strategies: BTreeMap<WorkKey, rk_npu_matmul_strategy>,
    w4_strategies: BTreeMap<WorkKey, rk_npu_w4a8_strategy_ex>,
    options: ModelOptions,
    domain_id: u32,
    cache_hits: usize,
    cache_misses: usize,
    tune_calls: usize,
    fallbacks: BTreeSet<WorkKey>,
    fallback_calls: usize,
    weight_reload_calls: usize,
    loaded_w4: usize,
    loaded_w8: usize,
    compression_scratch: Arc<AtomicBool>,
    weight_bytes: u64,
    lane: usize,
    domain: Arc<Domain>,
    context: Arc<Handle<rk_npu_ctx>>,
}

impl Drop for BackendInner {
    fn drop(&mut self) {
        self.domain.idle.lock().unwrap()[self.lane] = IdlePrefill::default();
    }
}

/// A domain owns shared workspaces; layer weights keep it alive through `Arc`.
#[derive(Clone)]
pub struct Backend(Arc<Mutex<BackendInner>>);
pub struct Linear {
    w4: Option<Handle<rk_npu_w4a8_weights>>,
    w8: Option<Handle<rk_npu_f32i8f32_weights>>,
    w8_rk3562: Option<Handle<rk_npu_rk3562_quant_b>>,
    w8_scales: Option<Vec<f32>>,
    key: Key,
    owner: Backend,
    compressed_layout_generation: Option<AtomicU64>,
}

/// Reclaim freed codec/loading allocations once a complete group has finished.
/// Execution lanes share the pending flag; callers must join them first.
/// Returns whether malloc_trim was called, even if no pages were reclaimable.
pub(crate) fn release_compression_scratch<'a>(
    backends: impl IntoIterator<Item = &'a Backend>,
) -> bool {
    let mut pending = false;
    for backend in backends {
        pending |= backend
            .0
            .lock()
            .unwrap()
            .compression_scratch
            .swap(false, Ordering::AcqRel);
    }
    if pending {
        unsafe { libc::malloc_trim(0) };
    }
    pending
}

fn attention_config(
    options: &ModelOptions,
    query_heads: usize,
    kv_heads: usize,
    dimension: usize,
    softmax_scale: f32,
) -> rk_npu_attention_f16_config {
    let mut config = rk_npu_attention_f16_config::default();
    unsafe { rk_npu_attention_f16_config_init(&mut config) };
    config.query_heads = query_heads as i32;
    config.kv_heads = kv_heads as i32;
    config.head_dim = dimension as i32;
    config.softmax_scale = softmax_scale;
    // Keep the public Attention call size independent of the Linear batch.
    config.max_query_rows = options.chunk.min(128) as i32;
    config.max_capacity = options.context.div_ceil(32) as i32 * 32;
    config.initial_capacity = config.max_capacity.min(128);
    config.core_mask = options.npu_mask;
    config.kv_tile = options.attention_tile as i32;
    config.flags = RK_NPU_ATTENTION_F16_STABLE_SOFTMAX;
    config
}

fn paged_attention_config(
    mut config: rk_npu_attention_f16_config,
    pool_tokens: usize,
) -> rk_npu_attention_f16_config {
    // Pool capacity is tile-aligned, so min also preserves the native
    // 32-row alignment used to represent the configured context.
    config.max_capacity = config.max_capacity.min(pool_tokens as i32);
    config.initial_capacity = config.initial_capacity.min(config.max_capacity);
    config.flags |= RK_NPU_ATTENTION_F16_PAGED_KV;
    config
}

fn validate_paged_attention(config: &rk_npu_attention_f16_config) -> Result<()> {
    let mut sizes = rk_npu_attention_f16_sizes::default();
    check(
        unsafe {
            rk_npu_attention_f16_query(
                config,
                config.max_capacity,
                config.max_query_rows,
                config.max_capacity,
                &mut sizes,
            )
        },
        "query maximum paged Attention geometry",
    )
    .with_context(|| {
        format!(
            "paged Attention cannot cover {} tokens with tile={}, KV heads={}, head dimension={}; reduce --ctx-size or --kv-pool-tokens",
            config.max_capacity, config.kv_tile, config.kv_heads, config.head_dim,
        )
    })
}

enum AttentionStorage {
    Dynamic,
    Pooled {
        new_pages: usize,
        pool_tokens: usize,
    },
}

impl Backend {
    pub fn attention_cache_bytes(
        options: &ModelOptions,
        query_heads: usize,
        kv_heads: usize,
        dimension: usize,
        softmax_scale: f32,
    ) -> Result<u64> {
        let config = attention_config(options, query_heads, kv_heads, dimension, softmax_scale);
        let mut sizes = rk_npu_attention_f16_sizes::default();
        check(
            unsafe {
                rk_npu_attention_f16_query(
                    &config,
                    config.max_capacity,
                    1,
                    config.max_capacity,
                    &mut sizes,
                )
            },
            "query native KV memory",
        )?;
        Ok(sizes.key_bytes + sizes.value_bytes + sizes.tail_bytes)
    }

    pub fn new(options: &ModelOptions, domain_id: u32) -> Result<Self> {
        #[cfg(rknpu_soc_rk3562)]
        let domain_id = {
            let _ = domain_id;
            0
        };
        if let Ok(value) = std::env::var("RK_NPU_W4A8_K_TILE_MULTIPLIER") {
            ensure!(
                value.parse::<f64>().ok() == Some(1.0),
                "certified W4 tiles require RK_NPU_W4A8_K_TILE_MULTIPLIER=1"
            );
        }
        if let Ok(value) = std::env::var("RK_NPU_W8A8_NPU_DEQUANT") {
            ensure!(
                value == "0",
                "RK_NPU_W8A8_NPU_DEQUANT must be 0 to preserve FP32 scales"
            );
        }
        ensure!(
            !options.compress_w8a8 || std::env::var("RK_NPU_I8_NPU_REDUCE").as_deref() != Ok("1"),
            "--compress-w8a8 requires RK_NPU_I8_NPU_REDUCE to be unset or 0"
        );
        ensure!(
            domain_id < RK_NPU_IOMMU_DOMAIN_COUNT,
            "IOMMU domain must be within 0..15"
        );
        let context = Handle::new(
            unsafe { rk_npu_open(ptr::null()) },
            rk_npu_close,
            "RK3588 NPU DRM context",
        )?;
        let domain = Handle::new(
            unsafe { rk_npu_iommu_domain_create(context.raw, domain_id) },
            rk_npu_iommu_domain_free,
            "NPU IOMMU domain",
        )
        .with_context(|| {
            format!(
                "cannot create NPU IOMMU domain {domain_id}; nonzero domains require RKNPU driver >= 0.9.0 with IOMMU enabled"
            )
        })?;
        if options.tune_search && !options.tune_cache.as_os_str().is_empty() {
            std::fs::create_dir_all(&options.tune_cache)?;
        }
        Ok(Self(Arc::new(Mutex::new(BackendInner {
            work: BTreeMap::new(),
            padding: LinearPadding::default(),
            moe_work: BTreeMap::new(),
            attention: None,
            kv_pool: None,
            material: BTreeMap::new(),
            w8_partitions: BTreeMap::new(),
            w8_strategies: BTreeMap::new(),
            w4_strategies: BTreeMap::new(),
            options: options.clone(),
            domain_id,
            cache_hits: 0,
            cache_misses: 0,
            tune_calls: 0,
            fallbacks: BTreeSet::new(),
            fallback_calls: 0,
            weight_reload_calls: 0,
            loaded_w4: 0,
            loaded_w8: 0,
            compression_scratch: Arc::new(AtomicBool::new(false)),
            weight_bytes: 0,
            lane: 0,
            domain: Domain::new(domain),
            context: Arc::new(context),
        }))))
    }

    pub fn load(&self, mut matrix: QuantMatrix, reload: Option<Reload>) -> Result<Linear> {
        matrix.validate()?;
        let mut b = self.0.lock().unwrap();
        #[allow(unused_mut)]
        let mut w4 = None;
        #[allow(unused_mut)]
        let mut w8: Option<Handle<rk_npu_f32i8f32_weights>> = None;
        #[allow(unused_assignments)]
        let mut quant_rk3562 = None;
        #[allow(unused_assignments)]
        let mut quant_scales = None;
        #[allow(unused_mut)]
        let mut profile = None;
        let kt;
        #[cfg(rknpu_soc_rk3562)]
        {
            ensure!(
                !b.options.compress_w8a8,
                "RK3562 packed W4/W8A8 path does not support --compress-w8a8 yet"
            );
            let bits = matrix.bits;
            let handle = Handle::new(
                unsafe {
                    rk_npu_rk3562_quant_b_create(
                        b.domain.raw,
                        matrix.n as i32,
                        matrix.k as i32,
                        bits as i32,
                        0,
                        0,
                    )
                },
                rk_npu_rk3562_quant_b_free,
                "RK3562 packed quantized weights",
            )?;
            check(
                unsafe { rk_npu_rk3562_quant_b_upload(handle.raw, matrix.codes.as_ptr()) },
                "upload RK3562 packed quantized weights",
            )?;
            kt = 0;
            b.weight_bytes += matrix.codes.len() as u64 + matrix.scales.len() as u64 * 4;
            if bits == 4 {
                b.loaded_w4 += 1;
            } else {
                b.loaded_w8 += 1;
            }
            quant_scales = Some(matrix.scales.clone());
            quant_rk3562 = Some(handle);
        }
        #[cfg(not(rknpu_soc_rk3562))]
        {
            if matrix.bits == 4 {
                let cfg = rk_npu_i4_weight_config {
                    K: matrix.k as i32,
                    N: matrix.n as i32,
                    k_tile: 0,
                };
                let handle = Handle::new(
                    unsafe {
                        rk_npu_w4a8_weights_create(
                            b.domain.raw,
                            &cfg,
                            matrix.codes.as_ptr(),
                            matrix.scales.as_ptr(),
                        )
                    },
                    rk_npu_w4a8_weights_free,
                    "certified W4 weights",
                )
                .with_context(|| format!("allocate weights in IOMMU domain {}", b.domain_id))?;
                let mut info = rk_npu_w4a8_weight_info::default();
                check(
                    unsafe { rk_npu_w4a8_weights_query(handle.raw, &mut info) },
                    "W4 weight query",
                )?;
                ensure!(
                    info.bound_relaxed == 0 && info.multiplier == 1.0,
                    "uncertified W4 weights"
                );
                kt = info.config.k_tile as usize;
                let mut bytes = 0;
                check(
                    unsafe { rk_npu_i4_weights_memory_query(&info.config, &mut bytes) },
                    "W4 weight memory",
                )?;
                b.weight_bytes += bytes + matrix.n as u64 * 8;
                b.loaded_w4 += 1;
                profile = Some(Arc::new(Handle::new(
                    unsafe { rk_npu_w4a8_tuning_profile_from_weights(handle.raw) },
                    rk_npu_w4a8_tuning_profile_free,
                    "W4 tuning profile",
                )?));
                w4 = Some(handle);
            } else if matrix.bits == 8 {
                kt = b.w8_partition(matrix.k, matrix.n)?;
                let cfg = rk_npu_matmul_weight_config {
                    K: matrix.k as i32,
                    N: matrix.n as i32,
                    k_tile: kt as i32,
                };
                let handle = Handle::new(
                    unsafe {
                        let create = if b.options.compress_w8a8 {
                            rk_npu_f32i8f32_weights_create_compress
                        } else {
                            rk_npu_f32i8f32_weights_create
                        };
                        create(
                            b.domain.raw,
                            &cfg,
                            matrix.codes.as_ptr(),
                            matrix.scales.as_ptr(),
                        )
                    },
                    rk_npu_f32i8f32_weights_free,
                    "W8 weights",
                )
                .with_context(|| format!("allocate weights in IOMMU domain {}", b.domain_id))?;
                let mut info = rk_npu_matmul_weight_requirements::default();
                check(
                    unsafe { rk_npu_f32i8f32_weights_memory_query(&cfg, &mut info) },
                    "W8 weight memory",
                )?;
                b.weight_bytes += info.bytes;
                b.loaded_w8 += 1;
                w8 = Some(handle);
            }
        }
        let key = (matrix.bits, matrix.k, matrix.n, kt);
        if !b.material.contains_key(&key) {
            if matrix.bits == 8 || !b.options.tune_search {
                matrix.codes = Vec::new();
            }
            let reload = if b.options.tune_search { reload } else { None };
            b.material.insert(
                key,
                Material {
                    matrix,
                    reload,
                    profile,
                },
            );
        }
        if quant_rk3562.is_none() {
            b.with_work(key, 1, |_| Ok(()))?;
        }
        let material = b.material.get_mut(&key).unwrap();
        if material.reload.is_some() {
            material.matrix.codes = Vec::new();
        }
        let compressed_layout_generation = (w8.is_some() && b.options.compress_w8a8).then(|| {
            b.compression_scratch.store(true, Ordering::Release);
            AtomicU64::new(unsafe {
                rk_npu_f32i8f32_weights_compressed_layout_generation(w8.as_ref().unwrap().raw)
            })
        });
        Ok(Linear {
            w4,
            w8,
            w8_rk3562: quant_rk3562,
            w8_scales: quant_scales,
            key,
            owner: self.clone(),
            compressed_layout_generation,
        })
    }

    pub fn attention(
        &self,
        query_heads: usize,
        kv_heads: usize,
        dimension: usize,
        softmax_scale: f32,
    ) -> Result<Attention> {
        self.attention_masked(
            query_heads,
            kv_heads,
            dimension,
            softmax_scale,
            false,
            AttentionStorage::Dynamic,
        )
    }
    pub(crate) fn pooled_attention(
        &self,
        query_heads: usize,
        kv_heads: usize,
        dimension: usize,
        softmax_scale: f32,
        new_pages: usize,
        pool_tokens: usize,
    ) -> Result<Attention> {
        self.attention_masked(
            query_heads,
            kv_heads,
            dimension,
            softmax_scale,
            false,
            AttentionStorage::Pooled {
                new_pages,
                pool_tokens,
            },
        )
    }

    pub(crate) fn kv_pool_info(&self) -> Option<KvPoolInfo> {
        let b = self.0.lock().unwrap();
        let pool = b.kv_pool.as_ref()?;
        let mut info = rk_npu_attention_f16_pool_info::default();
        check(
            unsafe { rk_npu_attention_f16_pool_get_info(pool.raw, &mut info) },
            "native KV pool",
        )
        .expect("live native KV pool");
        Some(info)
    }

    #[allow(dead_code, reason = "Used by continuous-batching models.")]
    pub(crate) fn domain_id(&self) -> u32 {
        self.0.lock().unwrap().domain_id
    }

    /// Temporary K/V and query scratch sized to one complete input sequence.
    pub fn full_attention(
        &self,
        heads: usize,
        dimension: usize,
        rows: usize,
    ) -> Result<FullAttention> {
        ensure!(
            rows > 0 && rows <= (i32::MAX as usize / 32) * 32,
            "image Attention rows exceed the native integer range: {rows}"
        );
        ensure!(
            dimension > 0 && dimension <= (i32::MAX as usize / 32) * 32,
            "invalid image attention head dimension {dimension}"
        );
        let b = self.0.lock().unwrap();
        let mut config = attention_config(
            &b.options,
            heads,
            heads,
            dimension.div_ceil(32) * 32,
            (dimension as f32).sqrt().recip(),
        );
        config.mask_mode = RK_NPU_ATTENTION_F16_NO_MASK;
        config.max_capacity = rows.div_ceil(32) as i32 * 32;
        config.initial_capacity = config.max_capacity;
        let work = AttentionWork::new(b.domain.raw, config, 0)?;
        let mut raw = ptr::null_mut();
        check(
            unsafe { rk_npu_attention_f16_cache_create(b.domain.raw, &config, &mut raw) },
            "allocate image K/V buffers",
        )?;
        Ok(FullAttention {
            logical_dim: dimension,
            kv: Handle::new(raw, rk_npu_attention_f16_cache_free, "image K/V buffers")?,
            work,
            owner: self.clone(),
        })
    }
    /// Bidirectional grouped-query attention for block diffusion drafting.
    pub fn noncausal_gqa(
        &self,
        query_heads: usize,
        kv_heads: usize,
        dimension: usize,
    ) -> Result<Attention> {
        self.attention_masked(
            query_heads,
            kv_heads,
            dimension,
            (dimension as f32).sqrt().recip(),
            true,
            AttentionStorage::Dynamic,
        )
    }
    fn attention_masked(
        &self,
        query_heads: usize,
        kv_heads: usize,
        dimension: usize,
        softmax_scale: f32,
        noncausal: bool,
        storage: AttentionStorage,
    ) -> Result<Attention> {
        let mut b = self.0.lock().unwrap();
        ensure!(
            kv_heads > 0
                && kv_heads <= 32
                && query_heads >= kv_heads
                && query_heads.is_multiple_of(kv_heads)
                && dimension > 0
                && dimension.is_multiple_of(32)
                && softmax_scale.is_finite()
                && softmax_scale > 0.0,
            "native GQA requires Hq divisible by Hkv, Hkv within 1..32, D divisible by 32 and a positive softmax scale"
        );
        let paged = matches!(storage, AttentionStorage::Pooled { .. });
        #[cfg(rknpu_soc_rk3562)]
        if !paged && !noncausal {
            return Attention::rk3562(
                self.clone(),
                b.context.raw,
                b.options.context,
                query_heads,
                kv_heads,
                dimension,
                softmax_scale,
                b.options.attention_tile,
            );
        }
        if b.attention.is_none() {
            let mut config =
                attention_config(&b.options, query_heads, kv_heads, dimension, softmax_scale);
            if noncausal {
                config.mask_mode = RK_NPU_ATTENTION_F16_NO_MASK;
            }
            if let AttentionStorage::Pooled { pool_tokens, .. } = storage {
                config = paged_attention_config(config, pool_tokens);
                validate_paged_attention(&config)?;
            }
            b.attention = Some(AttentionWork::new(b.domain.raw, config, b.options.chunk)?);
        }
        let cfg = b.attention.as_ref().unwrap().config;
        ensure!(
            cfg.query_heads as usize == query_heads
                && cfg.kv_heads as usize == kv_heads
                && cfg.head_dim as usize == dimension
                && cfg.softmax_scale == softmax_scale
                && (cfg.mask_mode == RK_NPU_ATTENTION_F16_NO_MASK) == noncausal
                && (cfg.flags & RK_NPU_ATTENTION_F16_PAGED_KV != 0) == paged,
            "attention workspace geometry mismatch"
        );
        let mut raw = ptr::null_mut();
        if let AttentionStorage::Pooled { new_pages, .. } = storage {
            if b.kv_pool.is_none() {
                let mut pool = ptr::null_mut();
                check(
                    unsafe { rk_npu_attention_f16_pool_create(b.domain.raw, &cfg, &mut pool) },
                    "create native KV pool",
                )?;
                b.kv_pool = Some(Handle::new(
                    pool,
                    rk_npu_attention_f16_pool_free,
                    "KV pool",
                )?);
            }
            let pool = b.kv_pool.as_ref().unwrap().raw;
            if new_pages != 0 {
                check(
                    unsafe { rk_npu_attention_f16_pool_add_capacity(pool, new_pages as u64) },
                    "budget native KV pages",
                )?;
            }
            check(
                unsafe { rk_npu_attention_f16_cache_create_pooled(pool, &mut raw) },
                "create native paged KV cache",
            )?;
        } else {
            check(
                unsafe { rk_npu_attention_f16_cache_create(b.domain.raw, &cfg, &mut raw) },
                "create native KV cache",
            )?;
        }
        Ok(Attention {
            cache: Mutex::new(Some(Handle::new(
                raw,
                rk_npu_attention_f16_cache_free,
                "KV cache",
            )?)),
            rk3562_cache: None,
            cpu_cache: None,
            query_heads,
            kv_heads,
            dimension,
            tile: cfg.kv_tile as usize,
            lut_exp: cfg.flags & RK_NPU_ATTENTION_F16_STABLE_SOFTMAX != 0
                && std::env::var_os("RK_NPU_ATTN_LUT_EXP").is_none_or(|v| v == "1"),
            softmax_scale,
            owner: self.clone(),
        })
    }

    pub fn prepare(&self, rows: usize) -> Result<()> {
        let m = bucket(rows)?;
        let mut b = self.0.lock().unwrap();
        let keys: Vec<_> = b.material.keys().copied().collect();
        for (index, key) in keys.iter().copied().enumerate() {
            #[cfg(rknpu_soc_rk3562)]
            if key.3 == 0 {
                // RK3562's specialized packed W4/W8A8 runner consumes the
                // per-layer weights directly and has no generic workspace.
                continue;
            }
            if b.options.tune_search && !b.work.contains_key(&(key, m)) {
                eprintln!(
                    "Tuning shapes {}/{}: domain={} W{} M={m} K={} N={} Ktile={}",
                    index + 1,
                    keys.len(),
                    b.domain_id,
                    key.0,
                    key.1,
                    key.2,
                    key.3
                );
            }
            b.with_work(key, m, |_| Ok(()))?;
        }
        Ok(())
    }
    #[allow(dead_code, reason = "Used by continuous-batching models.")]
    pub(crate) fn prepare_batch_padding(&self, max_rows: usize) -> Result<()> {
        for rows in (1..=max_rows).rev() {
            let padded = bucket(rows)?;
            if padded == rows {
                continue;
            }
            let mut backend = self.0.lock().unwrap();
            let (input, output) = backend
                .material
                .keys()
                .fold((0, 0), |(input, output), &(_, k, n, _)| {
                    (input.max(k), output.max(n))
                });
            backend.padding.grow(padded * input, padded * output);
            break;
        }
        Ok(())
    }
    pub fn retain_workspaces(&self, rows: &[usize]) -> Result<()> {
        let keep: Vec<_> = rows.iter().map(|&r| bucket(r)).collect::<Result<_>>()?;
        let mut b = self.0.lock().unwrap();
        b.work.retain(|(_, m), _| keep.contains(m));
        Ok(())
    }

    /// Select all required buckets before any lane can allocate and reclaim
    /// this domain's idle work.
    #[allow(
        dead_code,
        reason = "Only models retaining prefill select cached buckets."
    )]
    pub(crate) fn select_prefill_workspaces(&self, rows: &[usize]) -> Result<()> {
        let keep: Vec<_> = rows.iter().map(|&r| bucket(r)).collect::<Result<_>>()?;
        let mut b = self.0.lock().unwrap();
        b.work.retain(|(_, m), _| keep.contains(m));
        let domain = b.domain.clone();
        let mut idle = domain.idle.lock().unwrap();
        let lane = b.lane;
        b.work.extend(
            idle[lane]
                .linear
                .extract_if(.., |(_, m), _| keep.contains(m)),
        );
        Ok(())
    }

    pub(crate) fn park_prefill_workspace(&self, keep_rows: &[usize], chunk: usize) -> Result<()> {
        let keep: Vec<_> = keep_rows
            .iter()
            .map(|&r| bucket(r))
            .collect::<Result<_>>()?;
        let m = bucket(chunk)?;
        let mut b = self.0.lock().unwrap();
        if !keep.contains(&m) {
            let domain = b.domain.clone();
            let mut idle = domain.idle.lock().unwrap();
            let lane = b.lane;
            idle[lane]
                .linear
                .extend(b.work.extract_if(.., |(_, rows), _| *rows == m));
        }
        b.work.retain(|(_, rows), _| keep.contains(rows));
        Ok(())
    }

    pub(crate) fn domain_live_bytes(&self) -> u64 {
        self.0.lock().unwrap().domain_memory().live_bytes
    }
    pub(crate) fn idle_prefill_domain(&self) -> Option<u32> {
        let b = self.0.lock().unwrap();
        b.domain
            .idle
            .lock()
            .unwrap()
            .iter()
            .any(|lane| {
                !lane.linear.is_empty()
                    || lane.gdn.is_some()
                    || !lane.tf32.is_empty()
                    || !lane.floating.is_empty()
            })
            .then_some(b.domain_id)
    }

    pub(crate) fn discard_idle_prefill(&self) {
        self.0.lock().unwrap().domain.discard_idle();
    }
    pub fn weight_bytes(&self) -> u64 {
        self.0.lock().unwrap().weight_bytes
    }
    pub fn tune_operations(&self) -> usize {
        let backend = self.0.lock().unwrap();
        backend.cache_hits + backend.cache_misses
    }
    pub fn stats(&self) -> Value {
        let b = self.0.lock().unwrap();
        let idle = b.domain.idle.lock().unwrap();
        let idle_linear = &idle[b.lane].linear;
        let work = || b.work.values().chain(idle_linear.values());
        let linear_device_bytes = work().map(|w| w.bytes).sum::<u64>()
            + b.moe_work.values().map(|w| w.bytes).sum::<u64>();
        let workspace = linear_device_bytes + b.padding.bytes();
        let memory = b.domain_memory();
        let material: usize = b
            .material
            .values()
            .map(|m| m.matrix.codes.capacity() + m.matrix.scales.capacity() * 4)
            .sum();
        let staging = b.attention.as_ref().map_or(0, |w| {
            (w.q.capacity() + w.k.capacity() + w.v.capacity()) * 2 + w.output.capacity() * 4
        });
        let attention_device_bytes = b.attention.as_ref().map_or(0, |w| {
            let cfg = &w.config;
            let mut sizes = rk_npu_attention_f16_sizes::default();
            if unsafe {
                rk_npu_attention_f16_query(
                    cfg,
                    cfg.max_capacity,
                    cfg.max_query_rows,
                    cfg.max_capacity,
                    &mut sizes,
                )
            } != 0
            {
                return 0;
            }
            let tail = cfg.kv_heads as u64 * (cfg.head_dim + 32) as u64 * cfg.kv_tile as u64 * 2;
            sizes.query_bytes
                + 2 * sizes.score_bytes
                + sizes.mask_bytes
                + sizes.partial_bytes
                + 2 * tail
        });
        json!({"backend": "open-rknpu2", "loaded_w4": b.loaded_w4, "loaded_w8": b.loaded_w8,
            "idle_prefill_tf32_workspaces": idle[b.lane].tf32.len(),
            "idle_prefill_fp16_workspaces": idle[b.lane].floating.len(),
            "compress_w8a8": b.options.compress_w8a8,
            "weight_payload_bytes_estimated": b.options.compress_w8a8 && b.loaded_w8 > 0,
            "weight_payload_bytes": b.weight_bytes, "workspace_payload_bytes": workspace,
            "linear_device_workspace_bytes": linear_device_bytes,
            "attention_device_workspace_bytes_estimate": attention_device_bytes,
            "linear_padding_bytes": b.padding.bytes(),
            // Both execution lanes see the same context-level totals.
            "domain_memory": {
                "live_bytes": memory.live_bytes, "peak_bytes": memory.peak_bytes,
                "creates": memory.creates, "destroys": memory.destroys,
            },
            "tuning_material_bytes": material, "workspace_count": b.work.len() + idle_linear.len(),
            "swiglu_workspace_count": work().filter(|w| w.w4_swiglu.is_some()).count(),
            "attention_cpu_staging_bytes": staging, "tune_cache_hits": b.cache_hits,
            "tune_cache_misses": b.cache_misses, "npu_core_mask": b.options.npu_mask,
            "tune_calls": b.tune_calls, "strategy_fallbacks": b.fallbacks.len(),
            "strategy_fallback_calls": b.fallback_calls, "weight_reload_calls": b.weight_reload_calls,
            "weight_profile_creations": b.loaded_w4,
            "cpu_core_mask": b.options.cpu_mask, "certified_w4_tiles": true,
            "attention_geometry": b.attention.as_ref().map(|a| json!({
                "query_heads": a.config.query_heads, "kv_heads": a.config.kv_heads,
                "head_dim": a.config.head_dim, "softmax_scale": a.config.softmax_scale,
                "core_mask": a.active_core_mask,
            })),
            "weight_geometries": b.material.len(), "iommu_domain_id": b.domain_id})
    }
}

impl BackendInner {
    fn domain_memory(&self) -> rk_npu_domain_memory_stats {
        let mut stats = rk_npu_domain_memory_stats::default();
        let rc = unsafe { rk_npu_iommu_domain_memory_stats(self.domain.raw, &mut stats) };
        debug_assert_eq!(rc, 0);
        stats
    }

    fn cache_path(&self, key: Key, m: usize) -> Result<Option<CString>> {
        if self.options.tune_cache.as_os_str().is_empty() {
            return Ok(None);
        }
        let (bits, k, n, kt) = key;
        let identity = if bits == 4 {
            let profile = self
                .material
                .get(&key)
                .and_then(|material| material.profile.as_ref())
                .context("missing W4 tuning profile")?;
            let fingerprint = unsafe { rk_npu_w4a8_tuning_profile_fingerprint(profile.raw) };
            // Different weights with the same shape keep separate entries;
            // moving the same weights to another domain reuses their cache.
            format!("-fp{fingerprint:016x}")
        } else {
            String::new()
        };
        let path = self
            .options
            .tune_cache
            .join(format!("w{bits}-m{m}-k{k}-n{n}-kt{kt}{identity}.tune"));
        Ok(Some(CString::new(path.as_os_str().as_encoded_bytes())?))
    }
    #[cfg(not(rknpu_soc_rk3562))]
    fn w8_partition(&mut self, k: usize, n: usize) -> Result<usize> {
        if let Some(&tile) = self.w8_partitions.get(&(k, n)) {
            return Ok(tile);
        }
        let waves = k.div_ceil(4096);
        let balanced = |count: usize| k.div_ceil(count).div_ceil(32).saturating_mul(32).min(k);
        let prefill_rows = bucket(self.options.chunk)?;
        let permitted = |tile: usize| unsafe {
            rk_npu_matmul_k_partition_query(prefill_rows as i32, k as i32, tile as i32) == 0
        };
        let mut kt = k.min(4096);
        if !permitted(kt) {
            kt = k.min(2048);
        }
        if self.options.tune {
            let mut tiles = vec![k.min(4096), balanced(waves), k.min(2048)];
            if waves > 1 {
                tiles.push(balanced(waves + 1));
            }
            tiles.sort_unstable();
            tiles.dedup();
            let mut candidates = Vec::with_capacity(tiles.len());
            for tile in tiles.into_iter().filter(|&tile| permitted(tile)) {
                let decode = self.w8_strategy((8, k, n, tile), 1)?;
                if decode.total_us > 0.0 {
                    candidates.push((tile, 64.0 * decode.total_us));
                }
            }
            candidates.sort_by(|(_, a), (_, b)| a.total_cmp(b));

            let prefill_calls = 128usize.div_ceil(self.options.chunk) as f64;
            let mut best = f64::INFINITY;
            for (candidate, decode_cost) in candidates {
                // A later candidate's decode alone cannot beat this total.
                if decode_cost > best {
                    break;
                }
                let prefill = self.w8_strategy((8, k, n, candidate), prefill_rows)?;
                if prefill.total_us <= 0.0 {
                    continue;
                }
                let cost = decode_cost + prefill_calls * prefill.total_us;
                if cost < best || (cost == best && candidate < kt) {
                    best = cost;
                    kt = candidate;
                }
            }
        }
        ensure!(
            permitted(kt),
            "no legal W8 K partition for K={k}, M={prefill_rows}"
        );
        self.w8_partitions.insert((k, n), kt);
        Ok(kt)
    }
    fn w8_strategy(&mut self, key: Key, m: usize) -> Result<rk_npu_matmul_strategy> {
        if let Some(&strategy) = self.w8_strategies.get(&(key, m)) {
            return Ok(strategy);
        }
        let (_, k, n, kt) = key;
        let mut fastest = rk_npu_matmul_strategy::default();
        let mut found = false;
        if self.options.tune {
            let mut cfg = rk_npu_matmul_autotune_config::default();
            unsafe { rk_npu_matmul_autotune_config_init(&mut cfg, m as i32, n as i32, k as i32) };
            cfg.required_k_tile = kt as i32;
            cfg.allowed_npu_core_mask = self.options.npu_mask;
            cfg.allowed_cpu_core_mask = self.options.cpu_mask;
            cfg.warmup = 1;
            cfg.loops = 3;
            cfg.repeats = 3;
            let mut stable = rk_npu_matmul_strategy::default();
            let path = self.cache_path(key, m)?;
            let rc = if let Some(path) = &path {
                unsafe {
                    rk_npu_matmul_autotune_cache_load(
                        self.context.raw,
                        path.as_ptr(),
                        RK_NPU_MATMUL_F32I8F32_DYNAMIC,
                        &cfg,
                        &mut fastest,
                        &mut stable,
                    )
                }
            } else {
                RK_NPU_ERR_CACHE_MISS
            };
            if rc == 0 {
                self.cache_hits += 1;
                found = true;
            } else {
                check_cache_miss(rc, "W8 cache load")?;
                self.cache_misses += 1;
            }
            if !found && self.options.tune_search {
                cfg.verbose = 1;
                let mut hit = 0;
                let start = std::time::Instant::now();
                eprintln!("Tuning W8: M={m} K={k} N={n} Ktile={kt}, cache miss");
                self.tune_calls += 1;
                check(
                    unsafe {
                        rk_npu_matmul_autotune_cached(
                            self.context.raw,
                            &cfg,
                            RK_NPU_MATMUL_F32I8F32_DYNAMIC,
                            path.as_ref().map_or(ptr::null(), |p| p.as_ptr()),
                            0,
                            &mut fastest,
                            &mut stable,
                            &mut hit,
                        )
                    },
                    "W8 tune",
                )?;
                eprintln!(
                    "Tuning W8 done: {:.2}s, best={:.1}us",
                    start.elapsed().as_secs_f64(),
                    fastest.total_us
                );
                found = true;
            } else if self.options.tune_search {
                eprintln!(
                    "Tuning W8: M={m} K={k} N={n} Ktile={kt}, cache hit ({:.1}us)",
                    fastest.total_us
                );
            }
        }
        if !found {
            self.fallbacks.insert((key, m));
            fastest.op_kind = RK_NPU_MATMUL_F32I8F32_DYNAMIC;
            fastest.M = m as i32;
            fastest.N = n as i32;
            fastest.K = k as i32;
            fastest.k_tile = kt as i32;
            let active_mask = policy::w8_active_mask(self.options.npu_mask, n);
            let cores = active_mask.count_ones() as usize;
            fastest.n_tile = (n.div_ceil(32) / cores * 32).clamp(32, 1024) as i32;
            fastest.a_layout = RK_NPU_MATMUL_A_LAYOUT_NORMAL;
            fastest.c_layout = RK_NPU_MATMUL_C_LAYOUT_NATIVE;
            fastest.wave_count = k.div_ceil(kt) as i32;
            fastest.n_groups = (n.div_ceil(32) * 32).div_ceil(fastest.n_tile as usize) as i32;
            fastest.npu_core_mask = active_mask;
            fastest.cpu_core_mask = self.options.cpu_mask;
            fastest.cpu_threads = self.options.threads as i32;
        }
        self.w8_strategies.insert((key, m), fastest);
        Ok(fastest)
    }
    fn w4_strategy(&mut self, key: Key, m: usize) -> Result<rk_npu_w4a8_strategy_ex> {
        if let Some(&strategy) = self.w4_strategies.get(&(key, m)) {
            return Ok(strategy);
        }
        let (_, k, n, kt) = key;
        let mut fastest = rk_npu_w4a8_strategy_ex::default();
        let mut found = false;
        if self.options.tune {
            let material = self
                .material
                .get(&key)
                .context("missing W4 tuning material")?;
            let mut cfg = rk_npu_w4a8_autotune_config::default();
            unsafe { rk_npu_w4a8_autotune_config_init(&mut cfg, m as i32, n as i32, k as i32) };
            cfg.required_k_tile = kt as i32;
            cfg.k_tile_multiplier = 1.0;
            cfg.allowed_npu_core_mask = self.options.npu_mask;
            cfg.allowed_cpu_core_mask = self.options.cpu_mask;
            cfg.warmup = 1;
            cfg.loops = 3;
            cfg.repeats = 3;
            let mut stable = rk_npu_w4a8_strategy_ex::default();
            let path = self.cache_path(key, m)?;
            let rc = if let Some(path) = &path {
                unsafe {
                    rk_npu_w4a8_autotune_cache_load_profile_ex(
                        self.context.raw,
                        &cfg,
                        material.profile.as_ref().context("missing W4 profile")?.raw,
                        path.as_ptr(),
                        &mut fastest,
                        &mut stable,
                    )
                }
            } else {
                RK_NPU_ERR_CACHE_MISS
            };
            if rc == 0 {
                self.cache_hits += 1;
                found = true;
            } else {
                check_cache_miss(rc, "W4 cache load")?;
                self.cache_misses += 1;
            }
            if !found && self.options.tune_search {
                let reloaded;
                let source = if material.matrix.codes.is_empty() {
                    self.weight_reload_calls += 1;
                    reloaded = material
                        .reload
                        .as_ref()
                        .context("missing W4 tuning weight reload")?(
                    )?;
                    ensure!(
                        reloaded.bits == 4
                            && reloaded.k == k
                            && reloaded.n == n
                            && reloaded.codes.len() == k * n
                            && reloaded.scales.len() == n,
                        "tuning weight reload geometry mismatch"
                    );
                    &reloaded
                } else {
                    &material.matrix
                };
                cfg.verbose = 2;
                let mut hit = 0;
                let start = std::time::Instant::now();
                eprintln!("Tuning W4: M={m} K={k} N={n} Ktile={kt}, cache miss");
                self.tune_calls += 1;
                check(
                    unsafe {
                        rk_npu_w4a8_autotune_cached_ex(
                            self.context.raw,
                            &cfg,
                            source.codes.as_ptr(),
                            source.scales.as_ptr(),
                            path.as_ref().map_or(ptr::null(), |p| p.as_ptr()),
                            0,
                            &mut fastest,
                            &mut stable,
                            &mut hit,
                        )
                    },
                    "W4 tune",
                )?;
                eprintln!(
                    "Tuning W4 done: {:.2}s, best={:.1}us",
                    start.elapsed().as_secs_f64(),
                    fastest.base.total_us
                );
                found = true;
            } else if self.options.tune_search {
                eprintln!(
                    "Tuning W4: M={m} K={k} N={n} Ktile={kt}, cache hit ({:.1}us)",
                    fastest.base.total_us
                );
            }
        }
        if !found {
            self.fallbacks.insert((key, m));
            unsafe {
                rk_npu_w4a8_config_init(&mut fastest.base.config, m as i32, n as i32, k as i32);
                rk_npu_w4a8_options_init(&mut fastest.execution);
            }
            fastest.base.config.k_tile = kt as i32;
            fastest.base.config.m_tile = m.min(64) as i32;
            fastest.base.config.n_tile = (n.div_ceil(64) * 64).min(1024) as i32;
            fastest.base.config.npu_core_mask = policy::w4_active_mask(self.options.npu_mask, n);
            fastest.base.config.cpu_threads = self.options.threads as i32;
            fastest.base.config.pipeline = RK_NPU_W4A8_PIPELINED as i32;
            fastest.base.cpu_core_mask = self.options.cpu_mask;
        }
        self.w4_strategies.insert((key, m), fastest);
        Ok(fastest)
    }
    fn with_work<T>(
        &mut self,
        key: Key,
        m: usize,
        use_work: impl FnOnce(&mut Work) -> Result<T>,
    ) -> Result<T> {
        let wk = (key, m);
        let run = |work: &mut Work, options: &ModelOptions, fallbacks: &BTreeSet<WorkKey>| {
            if fallbacks.contains(&wk) {
                crate::progress::untuned(
                    options,
                    if key.0 == 4 { "W4" } else { "W8" },
                    m,
                    key.1,
                    key.2,
                    crate::progress::TuningSource::Target,
                );
            }
            use_work(work)
        };
        if let Some(work) = self.work.get_mut(&wk) {
            return run(work, &self.options, &self.fallbacks);
        }
        let idle = self.domain.idle.lock().unwrap()[self.lane]
            .linear
            .remove(&wk);
        let work = match idle {
            Some(work) => work,
            None => self.create_work(key, m)?,
        };
        run(
            self.work.entry(wk).or_insert(work),
            &self.options,
            &self.fallbacks,
        )
    }

    fn create_work(&mut self, key: Key, m: usize) -> Result<Work> {
        let (bits, _, _, _) = key;
        let mut work = Work {
            w4: None,
            w4_swiglu: None,
            w8: None,
            bytes: 0,
        };
        if bits == 4 {
            let strategy = self.w4_strategy(key, m)?;
            let mut info = rk_npu_w4a8_memory_info_ex::default();
            check(
                unsafe {
                    rk_npu_w4a8_memory_query_ex(
                        &strategy.base.config,
                        &strategy.execution,
                        &mut info,
                    )
                },
                "W4 memory query",
            )?;
            work.bytes = info.workspace_bytes;
            work.w4 = Some(Handle::new(
                unsafe {
                    rk_npu_w4a8_workspace_create_ex(
                        self.domain.raw,
                        &strategy.base.config,
                        &strategy.execution,
                    )
                },
                rk_npu_w4a8_workspace_free,
                "W4 workspace",
            )?);
        } else {
            let strategy = self.w8_strategy(key, m)?;
            let mut info = rk_npu_matmul_workspace_requirements::default();
            check(
                unsafe { rk_npu_matmul_workspace_memory_query(&strategy, &mut info) },
                "W8 memory query",
            )?;
            work.bytes = info.bytes;
            work.w8 = Some(Handle::new(
                unsafe { rk_npu_matmul_workspace_create(self.domain.raw, &strategy) },
                rk_npu_matmul_workspace_free,
                "W8 workspace",
            )?);
        }
        Ok(work)
    }

    fn with_swiglu_work<T>(
        &mut self,
        key: Key,
        m: usize,
        use_work: impl FnOnce(&mut Work) -> Result<T>,
    ) -> Result<T> {
        let mut strategy = self.w4_strategy(key, m)?;
        let threads = if m == 1 {
            1
        } else {
            self.options.threads as i32
        };
        if strategy.base.config.cpu_threads == threads
            && strategy.execution.reduce_backend == RK_NPU_W4A8_REDUCE_CPU
        {
            return self.with_work(key, m, use_work);
        }
        // Ordinary GEMM tuning excludes the activation. Keep its workspace
        // unchanged; only the fused call uses the measured SwiGLU CPU policy.
        strategy.base.config.cpu_threads = threads;
        strategy.execution.reduce_backend = RK_NPU_W4A8_REDUCE_CPU;
        let domain = self.domain.raw;
        self.with_work(key, m, |work| {
            if work.w4_swiglu.is_none() {
                let mut info = rk_npu_w4a8_memory_info_ex::default();
                check(
                    unsafe {
                        rk_npu_w4a8_memory_query_ex(
                            &strategy.base.config,
                            &strategy.execution,
                            &mut info,
                        )
                    },
                    "W4 SwiGLU memory query",
                )?;
                work.w4_swiglu = Some(Handle::new(
                    unsafe {
                        rk_npu_w4a8_workspace_create_ex(
                            domain,
                            &strategy.base.config,
                            &strategy.execution,
                        )
                    },
                    rk_npu_w4a8_workspace_free,
                    "W4 SwiGLU workspace",
                )?);
                work.bytes += info.workspace_bytes;
            }
            use_work(work)
        })
    }
}

impl Linear {
    pub(crate) fn compression_enabled(&self) -> bool {
        self.compressed_layout_generation.is_some()
    }

    pub fn k(&self) -> usize {
        self.key.1
    }
    pub fn n(&self) -> usize {
        self.key.2
    }
    pub fn run(&self, input: &[f32], output: &mut [f32], rows: usize) -> Result<()> {
        self.run_npu(input, output, rows, false)
    }
    #[allow(dead_code, reason = "Used by continuous-batching models.")]
    pub(crate) fn prepare_swiglu(&self, buckets: &[usize]) -> Result<()> {
        if self.w4.is_some() && self.n().is_multiple_of(64) {
            let mut backend = self.owner.0.lock().unwrap();
            let domain = backend.domain_id;
            for &rows in buckets {
                backend
                    .with_swiglu_work(self.key, bucket(rows)?, |_| Ok(()))
                    .with_context(|| format!("prepare SwiGLU M={rows} in IOMMU domain {domain}"))?;
            }
        }
        Ok(())
    }

    pub fn run_swiglu(&self, input: &[f32], output: &mut [f32], rows: usize) -> Result<bool> {
        // The RK3562 packed runner folds SwiGLU into its output pass: the
        // accumulators of the gate_up projection are read where the core wrote
        // them, so the 2 * width floats of a row never exist.
        if self.w8_rk3562.is_some() {
            if !self.n().is_multiple_of(32) || self.k() > 4096 {
                return Ok(false);
            }
            self.run_npu(input, output, rows, true)?;
            return Ok(true);
        }
        if self.w4.is_none() || !self.n().is_multiple_of(64) {
            return Ok(false);
        }
        self.run_npu(input, output, rows, true)?;
        Ok(true)
    }
    fn run_npu(&self, input: &[f32], output: &mut [f32], rows: usize, swiglu: bool) -> Result<()> {
        // The RK3562 packed runner takes any row count up to 256 and pads the
        // tile to sixteens itself; rounding a 33-row prompt up to 64 would
        // make the NPU compute the rows twice.
        let m = if self.w8_rk3562.is_some() {
            ensure!(
                (1..=256).contains(&rows),
                "linear batch must be within 1..256"
            );
            rows
        } else {
            bucket(rows)?
        };
        let width = if swiglu { self.n() / 2 } else { self.n() };
        ensure!(
            input.len() >= rows * self.k() && output.len() >= rows * width,
            "linear input/output shape mismatch"
        );
        let owner = self.owner.execution();
        let mut b = owner.0.lock().unwrap();
        let handles = |work: &mut Work| {
            let w4 = work
                .w4_swiglu
                .as_ref()
                .filter(|_| swiglu)
                .or(work.w4.as_ref());
            Ok((
                w4.map(|handle| handle.raw),
                work.w8.as_ref().map(|handle| handle.raw),
            ))
        };
        let (w4, w8) = if self.w8_rk3562.is_some() {
            (None, None)
        } else if swiglu {
            b.with_swiglu_work(self.key, m, handles)?
        } else {
            b.with_work(self.key, m, handles)?
        };
        let rk3562_domain = b.domain.raw;
        // The backend lock keeps both the native plans and padding storage
        // alive through the synchronous call and output copy.
        let padding = &mut b.padding;
        let (a, c) = if m != rows {
            let real_input = rows * self.k();
            let padded_input = m * self.k();
            padding.grow(padded_input, m * width);
            padding.input[..real_input].copy_from_slice(&input[..real_input]);
            padding.input[real_input..padded_input].fill(0.0);
            (padding.input.as_ptr(), padding.output.as_mut_ptr())
        } else {
            (input.as_ptr(), output.as_mut_ptr())
        };
        if let Some(weights) = &self.w8_rk3562 {
            let scales = self.w8_scales.as_ref().unwrap().as_ptr();
            check(
                unsafe {
                    if swiglu {
                        rk_npu_rk3562_quant_f32_packed_swiglu(
                            rk3562_domain,
                            m as i32,
                            self.n() as i32,
                            self.k() as i32,
                            self.key.0 as i32,
                            a,
                            ptr::null(),
                            weights.raw,
                            scales,
                            c,
                        )
                    } else {
                        rk_npu_rk3562_quant_f32_packed(
                            rk3562_domain,
                            m as i32,
                            self.n() as i32,
                            self.k() as i32,
                            self.key.0 as i32,
                            a,
                            ptr::null(),
                            weights.raw,
                            scales,
                            c,
                        )
                    }
                },
                "RK3562 packed W4/W8A8 run",
            )?;
        } else if let Some(weights) = &self.w4 {
            let raw = w4.unwrap();
            let rc = unsafe {
                if swiglu {
                    rk_npu_w4a8_run_swiglu_f32(raw, weights.raw, a, c, ptr::null_mut())
                } else {
                    rk_npu_w4a8_run_f32(raw, weights.raw, a, c, ptr::null_mut())
                }
            };
            check(rc, if swiglu { "W4 SwiGLU run" } else { "W4 run" })?;
        } else {
            check(
                unsafe {
                    rk_npu_f32i8f32_run_dynamic(w8.unwrap(), self.w8.as_ref().unwrap().raw, a, c)
                },
                "W8 run",
            )?;
        }
        if m != rows {
            output[..rows * width].copy_from_slice(&padding.output[..rows * width]);
        }
        if let Some(observed) = &self.compressed_layout_generation {
            let generation = unsafe {
                rk_npu_f32i8f32_weights_compressed_layout_generation(self.w8.as_ref().unwrap().raw)
            };
            // Native layouts are cached by N tile and shared across execution
            // lanes. Only actual cache creation requests scratch reclamation.
            if generation > observed.load(Ordering::Relaxed)
                && observed.fetch_max(generation, Ordering::Relaxed) < generation
            {
                b.compression_scratch.store(true, Ordering::Release);
            }
        }
        if b.fallbacks.contains(&(self.key, m)) {
            b.fallback_calls += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(not(rknpu_soc_rk3562))]
    #[ignore = "requires RK3588 NPU access"]
    fn w8_partition_skips_pruned_prefill_in_cache_only_mode() -> Result<()> {
        let _lock = crate::validation::BoardLock::acquire()?;
        let cache = tempfile::tempdir()?;
        let mut options = options(cache.path())?;
        options.tune = true;
        let backend = Backend::new(&options, 0)?;
        let mut b = backend.0.lock().unwrap();
        let (k, n) = (4096, 64);
        for (tile, rows, total_us) in [(2048, 1, 10.0), (4096, 1, 1.0), (4096, 64, 2.0)] {
            b.w8_strategies.insert(
                ((8, k, n, tile), rows),
                rk_npu_matmul_strategy {
                    total_us,
                    ..Default::default()
                },
            );
        }
        assert_eq!(b.w8_partition(k, n)?, 4096);
        assert_eq!(b.cache_misses, 0);
        assert!(b.fallbacks.is_empty());
        Ok(())
    }

    #[test]
    #[ignore = "requires exclusive RK3588 NPU access and a fresh test process"]
    fn untuned_tail_is_silent_until_regular_shape() -> Result<()> {
        let _lock = crate::validation::BoardLock::acquire()?;
        let cache = tempfile::tempdir()?;
        let mut options = options(cache.path())?;
        options.tune = true;
        let matrix = || QuantMatrix {
            bits: 8,
            k: 128,
            n: 128,
            codes: vec![1; 128 * 128],
            scales: vec![0.01; 128],
        };
        {
            let mut search = options.clone();
            search.tune_search = true;
            let tuner = Backend::new(&search, 0)?;
            let _linear = tuner.load(matrix(), None)?;
        }
        // Reuse tuned decode, leaving the new main batch and its tail untuned.
        options.chunk = 128;
        let backend = Backend::new(&options, 0)?;
        let _linear = backend.load(matrix(), None)?;
        // K-partition candidate cache misses are not selected workspaces.
        assert!(!crate::progress::notice_recorded());
        crate::progress::prefill_shape(true, || backend.prepare(17))?;
        assert!(crate::progress::take_notice().is_none());
        backend.prepare(128)?;
        let notice = crate::progress::take_notice().expect("main prefill cache miss");
        assert!(notice.contains("W8 M=128 K=128 N=128"));
        assert!(notice.contains(&format!("--tune-cache {:?}", cache.path())));
        eprintln!("{notice}");
        let second = Backend::new(&options, 1)?;
        let _linear = second.load(matrix(), None)?;
        second.prepare(128)?;
        assert!(crate::progress::take_notice().is_none());
        Ok(())
    }

    #[test]
    fn quantized_weight_buffers_must_match_declared_dimensions() {
        for bits in [4, 8] {
            let mut matrix = QuantMatrix {
                bits,
                k: 64,
                n: 128,
                codes: vec![0; 64 * 128],
                scales: vec![1.; 128],
            };
            assert!(matrix.validate().is_ok());
            matrix.codes.pop();
            assert!(matrix.validate().is_err());
            matrix.codes.push(0);
            matrix.scales.clear();
            assert!(matrix.validate().is_err());
            matrix.scales.resize(129, 1.);
            assert!(matrix.validate().is_err());
            matrix.k = usize::MAX;
            assert!(matrix.validate().is_err());
        }
    }

    fn options(cache: &std::path::Path) -> Result<ModelOptions> {
        let mut options = ModelOptions {
            path: Default::default(),
            context: 128,
            chunk: 64,
            prefill_ubatches: 1,
            threads: 2,
            npu_mask: 1,
            cpu_mask: 0,
            tune: false,
            tune_search: false,
            compress_w8a8: false,
            tune_cache: cache.into(),
            attention_tile: 256,
            vision_dtype: Default::default(),
            checkpoints: Default::default(),

            experts: Default::default(),

            speculation: Default::default(),
        };
        configure_cpu(&mut options)?;
        Ok(options)
    }

    #[test]
    #[cfg(not(rknpu_soc_rk3562))]
    fn paged_attention_checks_the_maximum_reachable_descriptor_geometry() -> Result<()> {
        let mut options = options(std::path::Path::new(""))?;
        options.context = 131_072;
        let scale = (256.0f32).sqrt().recip();
        let config = attention_config(&options, 16, 4, 256, scale);
        assert!(Backend::attention_cache_bytes(&options, 16, 4, 256, scale).is_ok());
        assert!(validate_paged_attention(&paged_attention_config(config, 131_072)).is_err());
        let small_pool = paged_attention_config(config, 4096);
        assert_eq!(small_pool.max_capacity, 4096);
        validate_paged_attention(&small_pool)?;
        options.context = 4001;
        let short_context =
            paged_attention_config(attention_config(&options, 16, 4, 256, scale), 131_072);
        assert_eq!(short_context.max_capacity, 4032);
        validate_paged_attention(&short_context)
    }

    #[test]
    #[cfg(rknpu_soc_rk3562)]
    fn rk3562_rejects_qwen_paged_attention_at_rkllm_context_limit() -> Result<()> {
        let mut options = options(std::path::Path::new(""))?;
        options.context = 2048;
        let scale = (64.0f32).sqrt().recip();
        let config = attention_config(&options, 14, 2, 64, scale);
        let pool = paged_attention_config(config, 2048);
        assert_eq!(pool.max_capacity, 2048);

        // RK3562's single-slot path uses its dedicated CPU attention backend;
        // the generic NPU paged-KV path does not accept this geometry.
        assert!(validate_paged_attention(&pool).is_err());
        Ok(())
    }

    fn oracle(matrix: &QuantMatrix, input: &[f32], rows: usize) -> Vec<f32> {
        let mut output = vec![0.0; rows * matrix.n];
        for row in 0..rows {
            let a = &input[row * matrix.k..(row + 1) * matrix.k];
            let maximum = a.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let scale = if maximum == 0.0 {
                1.0
            } else {
                (maximum / 127.0).max(f32::MIN_POSITIVE)
            };
            let quantized: Vec<_> = a
                .iter()
                .map(|x| (x * (1.0 / scale)).round().clamp(-127.0, 127.0) as i32)
                .collect();
            for n in 0..matrix.n {
                let sum: i32 = quantized
                    .iter()
                    .enumerate()
                    .map(|(k, a)| a * matrix.codes[k * matrix.n + n] as i32)
                    .sum();
                output[row * matrix.n + n] = (sum as f32 * scale) * matrix.scales[n];
            }
        }
        output
    }

    fn compare(actual: &[f32], expected: &[f32], tolerance: f32) {
        for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                a.is_finite() && (a - e).abs() <= tolerance * e.abs().max(1.0),
                "element {index}: actual={a} expected={e}"
            );
        }
    }

    #[test]
    fn w8_partition_policy_is_owned_by_the_operator() {
        for (rows, k, tile) in [
            (1, 8192, 2752),
            (4, 8192, 2752),
            (64, 8192, 2048),
            (64, 8192, 3072),
            (64, 8192, 4096),
            (64, 6144, 3072),
            (64, 2560, 2560),
            (64, 5120, 4096),
        ] {
            assert_eq!(unsafe { rk_npu_matmul_k_partition_query(rows, k, tile) }, 0);
        }
        for (rows, k, tile) in [
            (64, 8192, 2752),
            (5, 8192, 2752),
            (64, 3840, 3840),
            (64, 3840, 4096),
            (0, 8192, 4096),
            (64, 8192, 0),
        ] {
            assert_eq!(
                unsafe { rk_npu_matmul_k_partition_query(rows, k, tile) },
                RK_NPU_ERR_PARAM
            );
        }
    }

    #[test]
    #[ignore = "requires exclusive RK3588 NPU access"]
    fn quantized_linear_padding_and_swiglu() -> Result<()> {
        let _lock = crate::validation::BoardLock::acquire()?;
        let cache = tempfile::tempdir()?;
        let mut options = options(cache.path())?;
        options.tune = true;
        options.chunk = 256;
        options.context = 256;
        let backend = Backend::new(&options, 15)?;
        for bits in [4, 8] {
            let matrix = QuantMatrix {
                bits,
                k: 256,
                n: 256,
                codes: (0..256 * 256)
                    .map(|i| {
                        ((i * 13 + i / 256 * 7) % if bits == 4 { 16 } else { 255 }) as i16
                            - if bits == 4 { 8 } else { 127 }
                    })
                    .map(|x| x as i8)
                    .collect(),
                scales: (0..256).map(|n| 0.002 + (n % 11) as f32 * 0.0001).collect(),
            };
            let input: Vec<_> = (0..256 * 256)
                .map(|i| ((i * 17 + i / 256 * 3) % 127) as f32 / 63.0 - 1.0)
                .collect();
            let reference = oracle(&matrix, &input, 256);
            let linear = backend.load(
                matrix,
                Some(Box::new(|| bail!("cache-only path reloaded weights"))),
            )?;
            for rows in [
                1, 2, 3, 4, 5, 8, 9, 16, 17, 31, 32, 33, 65, 127, 128, 129, 191, 192, 193, 255, 256,
            ] {
                if bits == 4 && rows == 8 {
                    // Model a plain-GEMM cache entry selecting one CPU worker.
                    let mut b = backend.0.lock().unwrap();
                    let mut strategy = b.w4_strategy(linear.key, rows)?;
                    strategy.base.config.cpu_threads = 1;
                    b.w4_strategies.insert((linear.key, rows), strategy);
                    // The earlier ragged M5 case also uses bucket8.
                    b.work.remove(&(linear.key, rows));
                }
                let mut output = vec![0.0; rows * 256];
                linear.run(&input, &mut output, rows)?;
                compare(&output, &reference[..rows * 256], 2e-5);
                if rows == 1 && bits == 4 {
                    assert_eq!(backend.stats()["linear_padding_bytes"], 0);
                }

                if bits == 4 {
                    let mut middle = vec![0.0; rows * 128];
                    assert!(linear.run_swiglu(&input, &mut middle, rows)?);
                    let expected: Vec<_> = (0..rows)
                        .flat_map(|r| (0..128).map(move |n| (r, n)))
                        .map(|(r, n)| {
                            let gate = reference[r * 256 + n];
                            gate / (1.0 + (-gate).exp()) * reference[r * 256 + 128 + n]
                        })
                        .collect();
                    compare(&middle, &expected, 3e-5);
                    let bytes = backend.stats()["workspace_payload_bytes"].clone();
                    let first = middle.clone();
                    assert!(linear.run_swiglu(&input, &mut middle, rows)?);
                    assert_eq!(middle, first);
                    assert_eq!(backend.stats()["workspace_payload_bytes"], bytes);
                    linear.run(&input, &mut output, rows)?;
                    compare(&output, &reference[..rows * 256], 2e-5);
                    if rows == 8 {
                        assert_eq!(
                            backend.0.lock().unwrap().w4_strategies[&(linear.key, rows)]
                                .base
                                .config
                                .cpu_threads,
                            1,
                        );
                    }
                } else {
                    assert!(!linear.run_swiglu(&input, &mut output, rows)?);
                }
            }
        }
        backend.retain_workspaces(&[1, 64])?;
        assert_eq!(backend.stats()["workspace_count"], 4);
        assert_eq!(backend.stats()["swiglu_workspace_count"], 1);
        let lookups = backend.tune_operations();
        backend.prepare(3)?;
        backend.retain_workspaces(&[1, 64])?;
        backend.prepare(3)?;
        assert_eq!(backend.tune_operations(), lookups);
        assert_eq!(backend.stats()["tune_calls"], 0);
        assert_eq!(backend.stats()["weight_reload_calls"], 0);
        assert_eq!(std::fs::read_dir(cache.path())?.count(), 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires exclusive RK3588 NPU access"]
    fn native_gqa_append_and_layout() -> Result<()> {
        let _lock = crate::validation::BoardLock::acquire()?;
        let cache = tempfile::tempdir()?;
        let mut options = options(cache.path())?;
        options.context = 512;
        let backend = Backend::new(&options, 15)?;
        let attention = backend.attention(4, 1, 128, 1.0 / 128.0f32.sqrt())?;
        let q: Vec<_> = (0..4 * 4 * 128)
            .map(|i| ((i * 19) % 101) as f32 * 0.006 - 0.3)
            .collect();
        let k: Vec<_> = (0..4 * 128)
            .map(|i| ((i * 11) % 83) as f32 * 0.007 - 0.28)
            .collect();
        let v: Vec<_> = (0..4 * 128)
            .map(|i| ((i * 7) % 73) as f32 * 0.009 - 0.31)
            .collect();
        let half = |x: f32| f16::from_f32(x).to_f32();
        let mut expected = vec![0.0; q.len()];
        for r in 0..4 {
            for h in 0..4 {
                let mut scores: Vec<f32> = (0..=r)
                    .map(|j| {
                        (0..128)
                            .map(|d| {
                                half(q[(r * 4 + h) * 128 + d]) / 128.0f32.sqrt()
                                    * half(k[j * 128 + d])
                            })
                            .sum()
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                for score in &mut scores {
                    *score = (*score - max).exp();
                }
                let denominator: f32 = scores.iter().sum();
                for d in 0..128 {
                    expected[(r * 4 + h) * 128 + d] = scores
                        .iter()
                        .enumerate()
                        .map(|(j, s)| s / denominator * half(v[j * 128 + d]))
                        .sum();
                }
            }
        }
        let mut output = vec![0.0; q.len()];
        attention.run(
            &q[..3 * 4 * 128],
            &k[..3 * 128],
            &v[..3 * 128],
            &mut output[..3 * 4 * 128],
            3,
            0,
        )?;
        attention.run(
            &q[3 * 4 * 128..],
            &k[3 * 128..],
            &v[3 * 128..],
            &mut output[3 * 4 * 128..],
            1,
            3,
        )?;
        compare(&output, &expected, 0.02);
        ensure!(attention.bytes()? > 0, "empty KV allocation");
        let initial_bytes = attention.bytes()?;
        attention.reserve(512)?;
        assert!(attention.bytes()? > initial_bytes);

        let mut before = rk_npu_attention_f16_cache_info::default();
        check(
            unsafe {
                rk_npu_attention_f16_cache_get_info(
                    attention.cache.lock().unwrap().as_ref().unwrap().raw,
                    &mut before,
                )
            },
            "KV info",
        )?;
        attention.truncate(2)?;
        attention.truncate(2)?;
        assert!(attention.truncate(3).is_err());
        assert_eq!(
            unsafe {
                rk_npu_attention_f16_cache_truncate(
                    attention.cache.lock().unwrap().as_ref().unwrap().raw,
                    -1,
                )
            },
            RK_NPU_ERR_PARAM
        );
        let mut after = rk_npu_attention_f16_cache_info::default();
        check(
            unsafe {
                rk_npu_attention_f16_cache_get_info(
                    attention.cache.lock().unwrap().as_ref().unwrap().raw,
                    &mut after,
                )
            },
            "KV info",
        )?;
        assert_eq!(after.length, 2);
        assert_eq!(after.capacity, before.capacity);
        assert_eq!(after.generation, before.generation);
        assert_eq!(
            (after.key_bytes, after.value_bytes, after.tail_bytes),
            (before.key_bytes, before.value_bytes, before.tail_bytes)
        );
        {
            let mut b = backend.0.lock().unwrap();
            let context = b.context.raw;
            let workspace = b.attention.as_mut().unwrap().workspace.raw;
            let query: Vec<_> = q[4 * 128..2 * 4 * 128]
                .iter()
                .map(|&x| f16::from_f32(x).to_bits())
                .collect();
            check(
                unsafe {
                    rk_npu_attention_f16_run(
                        context,
                        workspace,
                        attention.cache.lock().unwrap().as_ref().unwrap().raw,
                        query.as_ptr(),
                        1,
                        1,
                        output.as_mut_ptr(),
                        ptr::null_mut(),
                        ptr::null(),
                    )
                },
                "query retained KV",
            )?;
        }
        compare(&output[..4 * 128], &expected[4 * 128..2 * 4 * 128], 0.02);
        let mut replacement_k = k.clone();
        let mut replacement_v = v.clone();
        for x in &mut replacement_k[2 * 128..] {
            *x = -*x + 0.17;
        }
        for x in &mut replacement_v[2 * 128..] {
            *x = -*x - 0.21;
        }
        let mut reused = vec![0.0; 2 * 4 * 128];
        attention.run(
            &q[2 * 4 * 128..],
            &replacement_k[2 * 128..],
            &replacement_v[2 * 128..],
            &mut reused,
            2,
            2,
        )?;
        let fresh = backend.attention(4, 1, 128, 1.0 / 128.0f32.sqrt())?;
        let mut recomputed = vec![0.0; q.len()];
        fresh.run(
            &q[..2 * 4 * 128],
            &replacement_k[..2 * 128],
            &replacement_v[..2 * 128],
            &mut recomputed[..2 * 4 * 128],
            2,
            0,
        )?;
        fresh.run(
            &q[2 * 4 * 128..],
            &replacement_k[2 * 128..],
            &replacement_v[2 * 128..],
            &mut recomputed[2 * 4 * 128..],
            2,
            2,
        )?;
        compare(&reused, &recomputed[2 * 4 * 128..], 1e-6);
        attention.truncate(0)?;
        attention.run(
            &q[..4 * 128],
            &k[..128],
            &v[..128],
            &mut output[..4 * 128],
            1,
            0,
        )?;
        compare(&output[..4 * 128], &expected[..4 * 128], 0.02);
        attention.reset()?;
        attention.run(
            &q[..4 * 128],
            &k[..128],
            &v[..128],
            &mut output[..4 * 128],
            1,
            0,
        )?;
        compare(&output[..4 * 128], &expected[..4 * 128], 0.02);
        Ok(())
    }

    #[test]
    #[ignore = "requires RK3588 NPU"]
    fn generic_attention_geometries_match_cpu() -> Result<()> {
        let _lock = crate::validation::BoardLock::acquire()?;
        for (qh, kh, d, scale) in [
            (40, 8, 64, 1.0 / 64.0),
            (16, 2, 128, 1.0 / 128.0f32.sqrt()),
            (4, 4, 32, 1.0 / 32.0f32.sqrt()),
            (12, 4, 96, 1.0 / 96.0f32.sqrt()),
            (20, 4, 160, 1.0 / 160.0f32.sqrt()),
            (16, 1, 192, 1.0 / 192.0f32.sqrt()),
            (16, 4, 256, 1.0 / 256.0f32.sqrt()),
        ] {
            let cache = tempfile::tempdir()?;
            let mut opts = options(cache.path())?;
            opts.npu_mask = 7;
            opts.context = 512;
            let backend = Backend::new(&opts, 0)?;
            let attention = backend.attention(qh, kh, d, scale)?;
            let count = 66;
            let q: Vec<_> = (0..count * qh * d)
                .map(|i| ((i * 17 % 257) as f32 - 128.0) * 0.013)
                .collect();
            let k: Vec<_> = (0..count * kh * d)
                .map(|i| ((i * 13 % 251) as f32 - 125.0) * 0.017)
                .collect();
            let v: Vec<_> = (0..count * kh * d)
                .map(|i| ((i * 7 % 241) as f32 - 120.0) * 0.011)
                .collect();
            let half = |x: f32| f16::from_f32(x).to_f32();
            let oracle = |row: usize, keys: &[f32], values: &[f32]| {
                let mut expected = vec![0.0; qh * d];
                for h in 0..qh {
                    let kv = h / (qh / kh);
                    let mut scores: Vec<f32> = (0..=row)
                        .map(|pos| {
                            (0..d)
                                .map(|j| {
                                    half(q[(row * qh + h) * d + j])
                                        * half(keys[(pos * kh + kv) * d + j])
                                        * scale
                                })
                                .sum()
                        })
                        .collect();
                    let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    for s in &mut scores {
                        *s = (*s - maximum).exp();
                    }
                    let denominator: f32 = scores.iter().sum();
                    for j in 0..d {
                        expected[h * d + j] = scores
                            .iter()
                            .enumerate()
                            .map(|(pos, s)| s / denominator * half(values[(pos * kh + kv) * d + j]))
                            .sum();
                    }
                }
                expected
            };
            let mut output = vec![0.0; count * qh * d];
            for (position, rows) in [(0, 33), (33, 32), (65, 1)] {
                attention.run(
                    &q[position * qh * d..(position + rows) * qh * d],
                    &k[position * kh * d..(position + rows) * kh * d],
                    &v[position * kh * d..(position + rows) * kh * d],
                    &mut output[position * qh * d..(position + rows) * qh * d],
                    rows,
                    position,
                )?;
            }
            for row in [0, 1, 16, 31, 32, 33, 64, 65] {
                compare(
                    &output[row * qh * d..(row + 1) * qh * d],
                    &oracle(row, &k, &v),
                    0.01,
                );
            }
            attention.reserve(512)?;
            attention.truncate(17)?;
            let mut new_v = v.clone();
            for x in &mut new_v[17 * kh * d..] {
                *x = -*x + 0.4;
            }
            attention.run(
                &q[17 * qh * d..19 * qh * d],
                &k[17 * kh * d..19 * kh * d],
                &new_v[17 * kh * d..19 * kh * d],
                &mut output[..2 * qh * d],
                2,
                17,
            )?;
            compare(&output[qh * d..2 * qh * d], &oracle(18, &k, &new_v), 0.01);
            let mask = backend
                .0
                .lock()
                .unwrap()
                .attention
                .as_ref()
                .unwrap()
                .active_core_mask;
            assert_eq!(
                mask,
                match kh {
                    1 => 1,
                    2 => 3,
                    _ => 7,
                }
            );
        }
        Ok(())
    }

    /// The RK3562 attention computes its steps on the CPU from a host copy
    /// of K/V, and the reference of a row follows the backend that
    /// `cpu_attention` picks for its step.  Every row is checked across
    /// prefill chunks, decode steps, truncation and a reset.
    #[test]
    #[cfg(rknpu_soc_rk3562)]
    #[ignore = "requires RK3562 NPU access"]
    fn rk3562_attention_steps_match_reference() -> Result<()> {
        use crate::npu::attention::cpu_attention;
        use std::cell::Cell;
        let _lock = crate::validation::BoardLock::acquire()?;
        for (qh, kh, d, scale) in [
            (14, 2, 64, 1.0 / 64.0f32.sqrt()),
            (4, 1, 128, 1.0 / 128.0f32.sqrt()),
        ] {
            let cache = tempfile::tempdir()?;
            let mut opts = options(cache.path())?;
            // The native cache rounds reserve requests to 32 tokens.
            opts.context = 1152;
            let backend = Backend::new(&opts, 0)?;
            let attention = backend.attention(qh, kh, d, scale)?;
            // A model reserves before it runs; the native cache starts small.
            attention.reserve(1136)?;
            let count = 1136;
            let q: Vec<f32> = (0..count * qh * d)
                .map(|i| ((i * 17 % 257) as f32 - 128.0) * 0.013)
                .collect();
            let k: Vec<f32> = (0..count * kh * d)
                .map(|i| ((i * 13 % 251) as f32 - 125.0) * 0.017)
                .collect();
            let v: Vec<f32> = (0..count * kh * d)
                .map(|i| ((i * 7 % 241) as f32 - 120.0) * 0.011)
                .collect();
            let half = |x: f32| f16::from_f32(x).to_f32();
            // The native attention reads every input rounded to F16.
            let reference = |row: usize, keys: &[f32], values: &[f32], native: bool| {
                let mut expected = vec![0.0; qh * d];
                for h in 0..qh {
                    let kv = h / (qh / kh);
                    let mut scores: Vec<f32> = (0..=row)
                        .map(|pos| {
                            (0..d)
                                .map(|j| {
                                    let mut a = q[(row * qh + h) * d + j];
                                    let mut b = keys[(pos * kh + kv) * d + j];
                                    if native {
                                        a = half(a);
                                        b = half(b);
                                    }
                                    a * b * scale
                                })
                                .sum()
                        })
                        .collect();
                    let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    for s in &mut scores {
                        *s = (*s - maximum).exp();
                    }
                    let denominator: f32 = scores.iter().sum();
                    for j in 0..d {
                        expected[h * d + j] = scores
                            .iter()
                            .enumerate()
                            .map(|(pos, s)| {
                                let value = values[(pos * kh + kv) * d + j];
                                s / denominator * if native { half(value) } else { value }
                            })
                            .sum();
                    }
                }
                expected
            };
            let mut output = vec![0.0; count * qh * d];
            // Rows checked, and of them the rows the native path took.
            let (rows_checked, native_rows) = (Cell::new(0), Cell::new(0));
            let mut step = |attention: &Attention, rows: usize, position: usize| -> Result<usize> {
                attention
                    .run(
                        &q[position * qh * d..(position + rows) * qh * d],
                        &k[position * kh * d..(position + rows) * kh * d],
                        &v[position * kh * d..(position + rows) * kh * d],
                        &mut output[position * qh * d..(position + rows) * qh * d],
                        rows,
                        position,
                    )
                    .with_context(|| format!("attention run rows={rows} position={position}"))?;
                let native = !cpu_attention(rows, position);
                for row in position..position + rows {
                    compare(
                        &output[row * qh * d..(row + 1) * qh * d],
                        &reference(row, &k, &v, native),
                        if native { 0.02 } else { 1e-3 },
                    );
                }
                Ok(if native { rows } else { 0 })
            };
            let mut steps = |attention: &Attention, steps: &[(usize, usize)]| -> Result<()> {
                for &(rows, position) in steps {
                    rows_checked.set(rows_checked.get() + rows);
                    native_rows.set(native_rows.get() + step(attention, rows, position)?);
                }
                Ok(())
            };
            steps(&attention, &[(33, 0), (32, 33), (64, 65)])?;
            // A decode row is cut into key ranges over the threads.
            steps(
                &attention,
                &(129..531).map(|position| (1, position)).collect::<Vec<_>>(),
            )?;
            // Every chunk of the step runs on the CPU tiles.
            steps(&attention, &[(64, 531)])?;
            // A cut to a position inside the last step.
            attention.truncate(560)?;
            steps(
                &attention,
                &(560..1136)
                    .step_by(64)
                    .map(|position| (64, position))
                    .collect::<Vec<_>>(),
            )?;
            assert_eq!((rows_checked.get(), native_rows.get()), (1171, 0));
            // Cuts to a short prefix and to the first rows, a reset, and a
            // cut right after a prefill.
            attention.truncate(300)?;
            steps(&attention, &[(1, 300), (64, 301)])?;
            attention.truncate(17)?;
            steps(&attention, &[(1, 17)])?;
            attention.reset()?;
            steps(&attention, &[(33, 0)])?;
            attention.truncate(5)?;
            steps(&attention, &[(1, 5)])?;
            assert_eq!((rows_checked.get(), native_rows.get()), (1271, 0));
        }
        Ok(())
    }
}
