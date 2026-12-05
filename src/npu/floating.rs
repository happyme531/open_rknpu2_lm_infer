//! Static floating Linear through the public FP16/BF16 MM ABI. Ordinary calls
//! load shape profiles; explicit preparation can search complete host calls.
use super::*;
use crate::progress::TuningSource;
use std::time::Instant;
#[cfg(test)]
#[path = "floating_tests.rs"]
mod tests;

pub(super) struct FloatWork {
    untuned: bool,
    workspace: Handle<rk_npu_mm_tuned_workspace>,
    strategy: rk_npu_mm_strategy,
    last_used: Instant,
}
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Activation {
    None,
    GeluTanh,
}
type WorkKey = (usize, usize, Activation, usize);
pub(super) type Workspaces = BTreeMap<WorkKey, FloatWork>;
const VISION_WORKSPACES_PER_PROJECTION: usize = 2;

fn projection_workspaces(
    works: &Workspaces,
    k: usize,
    n: usize,
    activation: Activation,
) -> impl Iterator<Item = (&WorkKey, &FloatWork)> + Clone {
    works.range((k, n, activation, 0)..=(k, n, activation, usize::MAX))
}

#[derive(Clone)]
pub struct FloatBackend {
    // Vision keeps two logical row shapes per projection. Decoders keep one
    // changing row shape and, when requested, a separate full prefill shape.
    work: Arc<Mutex<Workspaces>>,
    device: Backend,
    dtype: rk_npu_mm_dtype,
    host_type: rk_npu_mm_host_type,
    source: TuningSource,
    prefill_chunk: Option<usize>,
}
pub struct FloatLinear {
    weight: Handle<rk_npu_mm_tuned_weights>,
    bias: Vec<f32>,
    k: usize,
    n: usize,
    owner: FloatBackend,
    activation: Activation,
}
fn cache_directory(options: &ModelOptions) -> Result<Option<CString>> {
    if options.tune_cache.as_os_str().is_empty() {
        Ok(None)
    } else {
        Ok(Some(CString::new(
            options
                .tune_cache
                .join("floating")
                .to_string_lossy()
                .as_bytes(),
        )?))
    }
}
fn config(
    b: &BackendInner,
    k: usize,
    n: usize,
    rows: usize,
    dtype: rk_npu_mm_dtype,
    host_type: rk_npu_mm_host_type,
    activation: Activation,
) -> Result<rk_npu_mm_autotune_config> {
    ensure!(
        [k, n, rows].iter().all(|&v| v > 0 && v <= 65504),
        "floating Linear dimensions must be within 1..65504"
    );
    let mut c = rk_npu_mm_autotune_config::default();
    unsafe { rk_npu_mm_autotune_config_init(&mut c, rows as i32, n as i32, k as i32) };
    c.dtype = dtype;
    c.host_type = host_type;
    c.with_bias = 1;
    let _ = activation; // This fork's raw-MM ABI has no fused activation.
    c.allowed_npu_core_mask = b.options.npu_mask;
    c.allowed_cpu_core_mask = b.options.cpu_mask;
    Ok(c)
}
impl FloatBackend {
    pub fn new(device: Backend) -> Self {
        Self::with_dtype(device, RK_NPU_MM_F16)
    }
    /// FP16 auxiliary decoder matrices. Cache misses use short M tiles and
    /// distribute independent output channels across the permitted NPU cores.
    pub fn for_decoder(device: Backend) -> Self {
        let mut backend = Self::new(device);
        backend.source = TuningSource::Dflash;
        backend
    }
    #[cfg(feature = "model-ling3tiny")]
    pub(crate) fn with_prefill_workspace(mut self, rows: usize) -> Self {
        self.prefill_chunk = Some(rows);
        self
    }
    fn work_key(&self, k: usize, n: usize, rows: usize, activation: Activation) -> WorkKey {
        (
            k,
            n,
            activation,
            if self.keeps_vision_rows() || self.prefill_chunk == Some(rows) {
                rows
            } else {
                0
            },
        )
    }
    fn prepared<'a>(
        &self,
        works: &'a Workspaces,
        k: usize,
        n: usize,
        activation: Activation,
    ) -> Option<&'a FloatWork> {
        if self.keeps_vision_rows() {
            return projection_workspaces(works, k, n, activation)
                .map(|(_, work)| work)
                .max_by_key(|work| work.last_used);
        }
        works
            .get(&(k, n, activation, 0))
            .or_else(|| works.get(&(k, n, activation, self.prefill_chunk?)))
    }
    pub(crate) fn select_prefill_workspaces(&self, rows: &[usize]) {
        let mut work = self.work.lock().unwrap();
        work.retain(|_, w| rows.contains(&(w.strategy.M as usize)));
        let b = self.device.0.lock().unwrap();
        let mut idle = b.domain.idle.lock().unwrap();
        work.extend(
            idle[b.lane]
                .floating
                .extract_if(.., |_, w| rows.contains(&(w.strategy.M as usize))),
        );
    }
    pub(crate) fn finish_prefill(&self, rows: &[usize], prefill: Option<usize>) {
        let mut work = self.work.lock().unwrap();
        if let Some(prefill) = prefill.filter(|m| !rows.contains(m)) {
            let b = self.device.0.lock().unwrap();
            b.domain.idle.lock().unwrap()[b.lane]
                .floating
                .extend(work.extract_if(.., |&(_, _, _, m), _| m == prefill));
        }
        work.retain(|_, w| rows.contains(&(w.strategy.M as usize)));
    }
    #[allow(
        dead_code,
        reason = "The shared floating backend is available without a Qwen decoder."
    )]
    pub(crate) fn for_mtp(device: Backend) -> Self {
        let mut backend = Self::for_decoder(device);
        backend.source = TuningSource::Mtp;
        backend
    }
    fn is_decoder(&self) -> bool {
        matches!(self.source, TuningSource::Mtp | TuningSource::Dflash)
    }
    fn keeps_vision_rows(&self) -> bool {
        matches!(self.source, TuningSource::Vision)
    }
    /// Native BF16 arithmetic and resident BF16 weights, with FP32 host IO.
    pub fn bf16(device: Backend) -> Self {
        Self::with_dtype(device, RK_NPU_MM_BF16)
    }
    /// FP16 activation storage; no full-tensor FP32 conversion at Linear boundaries.
    pub fn fp16_storage(device: Backend) -> Self {
        let mut backend = Self::with_dtype(device, RK_NPU_MM_F16);
        backend.host_type = RK_NPU_MM_HOST_STORAGE;
        backend
    }
    fn with_dtype(device: Backend, dtype: rk_npu_mm_dtype) -> Self {
        Self {
            work: Arc::new(Mutex::new(BTreeMap::new())),
            device,
            dtype,
            host_type: RK_NPU_MM_HOST_F32,
            source: TuningSource::Vision,
            prefill_chunk: None,
        }
    }
    /// Search is controlled by the explicit tune_search option. Ordinary
    /// inference loads profiles and uses the baseline on a cache miss.
    pub fn prepare(&self, k: usize, n: usize, rows: usize) -> Result<()> {
        self.prepare_with_activation(k, n, rows, Activation::None)
    }
    pub(crate) fn prepare_with_activation(
        &self,
        k: usize,
        n: usize,
        rows: usize,
        activation: Activation,
    ) -> Result<()> {
        let mut works = self.work.lock().unwrap();
        self.prepare_for_weights(&mut works, k, n, rows, activation, ptr::null())
    }
    fn prepare_for_weights(
        &self,
        works: &mut Workspaces,
        k: usize,
        n: usize,
        rows: usize,
        activation: Activation,
        weight: *const rk_npu_mm_tuned_weights,
    ) -> Result<()> {
        let key = self.work_key(k, n, rows, activation);
        if let Some(work) = works.get_mut(&key).filter(|w| {
            w.strategy.M as usize == rows
                && (weight.is_null()
                    || unsafe { rk_npu_mm_tuned_weights_match(weight, &w.strategy) } == 0)
        }) {
            if self.keeps_vision_rows() {
                work.last_used = Instant::now();
            }
            if work.untuned && !crate::progress::notice_recorded() {
                self.report_untuned(rows, k, n);
            }
            return Ok(());
        }
        let mut b = self.device.0.lock().unwrap();
        let cfg = config(&b, k, n, rows, self.dtype, self.host_type, activation)?;
        let mut strategy = rk_npu_mm_strategy::default();
        let mut found = false;
        if b.options.tune {
            let path = cache_directory(&b.options)?;
            let rc = if let Some(path) = &path {
                unsafe {
                    rk_npu_mm_autotune_cache_load(
                        b.context.raw,
                        &cfg,
                        path.as_ptr(),
                        &mut strategy,
                        ptr::null_mut(),
                    )
                }
            } else {
                RK_NPU_ERR_CACHE_MISS
            };
            if rc == 0 {
                b.cache_hits += 1;
                found = true;
            } else {
                check_cache_miss(rc, "floating cache load")?;
                b.cache_misses += 1;
            }
            if !found && b.options.tune_search {
                let mut cfg = cfg;
                cfg.verbose = i32::from(tracing::enabled!(tracing::Level::DEBUG));
                eprintln!(
                    "Tuning floating: dtype={} activation={activation:?} M={rows} K={k} N={n}",
                    self.dtype
                );
                b.tune_calls += 1;
                check(
                    unsafe {
                        if let Some(path) = &path {
                            rk_npu_mm_autotune_cached(
                                b.domain.raw,
                                &cfg,
                                path.as_ptr(),
                                0,
                                &mut strategy,
                                ptr::null_mut(),
                                ptr::null_mut(),
                            )
                        } else {
                            rk_npu_mm_autotune(b.domain.raw, &cfg, &mut strategy, ptr::null_mut())
                        }
                    },
                    "floating tune",
                )?;
                found = true;
            }
        }
        if found
            && self.is_decoder()
            && (strategy.options.n_tile > 4096 || (strategy.options.n_tile == 0 && n > 4096))
        {
            // Keep the validated mixed FP16/INT8 recipe even when a
            // float-only profile selected a wider output-channel task.
            found = false;
            b.fallback_calls += 1;
        }
        if found && !weight.is_null() {
            let rc = unsafe { rk_npu_mm_tuned_weights_match(weight, &strategy) };
            if rc != 0 {
                check_cache_miss(rc, "floating resident strategy")?;
                found = false;
                b.fallback_calls += 1;
            }
        }
        if !found {
            check(
                unsafe { rk_npu_mm_strategy_default(&cfg, &mut strategy) },
                "default floating strategy",
            )?;
            // The library baseline reserves 128 physical rows even for one
            // logical token. Wide auxiliary projections need only their real
            // rows; keeping the tile small also bounds the input CBUF footprint.
            if self.is_decoder() {
                strategy.m_tile = rows.min(32) as i32;
                let cores = b.options.npu_mask.count_ones() as usize;
                strategy.options.n_tile =
                    n.div_ceil(cores).div_ceil(32).saturating_mul(32).min(4096) as i32;
            }
        }
        let mut raw = ptr::null_mut();
        check(
            unsafe { rk_npu_mm_tuned_workspace_create(b.domain.raw, &strategy, &mut raw) },
            "floating workspace",
        )?;
        let workspace = Handle::new(raw, rk_npu_mm_tuned_workspace_free, "floating workspace")?;
        if self.keeps_vision_rows() && !works.contains_key(&key) {
            let siblings = projection_workspaces(works, k, n, activation);
            if siblings.clone().count() >= VISION_WORKSPACES_PER_PROJECTION
                && let Some(victim) = siblings
                    .min_by_key(|(_, w)| w.last_used)
                    .map(|(&key, _)| key)
            {
                works.remove(&victim);
            }
        }
        works.insert(
            key,
            FloatWork {
                untuned: !found,
                workspace,
                strategy,
                last_used: Instant::now(),
            },
        );
        if !found {
            crate::progress::untuned(&b.options, "FP16/BF16", rows, k, n, self.source);
        }
        Ok(())
    }
    fn report_untuned(&self, rows: usize, k: usize, n: usize) {
        let b = self.device.0.lock().unwrap();
        crate::progress::untuned(&b.options, "FP16/BF16", rows, k, n, self.source);
    }
    /// The currently prepared strategy, including measured complete-call cost.
    pub fn profile(&self, k: usize, n: usize) -> Result<Value> {
        self.profile_with_activation(k, n, Activation::None)
    }
    pub(crate) fn profile_with_activation(
        &self,
        k: usize,
        n: usize,
        activation: Activation,
    ) -> Result<Value> {
        let works = self.work.lock().unwrap();
        let s = &self
            .prepared(&works, k, n, activation)
            .context("floating shape is not prepared")?
            .strategy;
        Ok(json!({
            "m": s.M, "k": s.K, "n": s.N, "dtype": s.dtype, "host_type": s.host_type,
            "activation": match activation { Activation::None => "none", Activation::GeluTanh => "gelu_tanh (unsupported by rknpu-ops raw MM)" },
            "m_tile": s.m_tile, "n_tile": s.options.n_tile,
            "task_m_tile": s.task_m_tile, "fused_io": s.fused_io,
            "k_tile": s.k_tile, "npu_reduce": i32::from(s.k_tile > 0),
            "a_layout": s.options.a_layout, "c_layout": s.options.c_layout,
            "split_k": s.options.split_k, "npu_mask": s.options.allowed_npu_core_mask,
            "cpu_mask": s.cpu_core_mask, "cpu_threads": s.cpu_threads,
            "revision": s.tuning_revision, "total_us": s.total_us,
            "robust_us": s.robust_us, "jitter_pct": s.jitter_pct,
            "workspace_us": s.workspace_us, "weight_us": s.weight_us,
            "max_abs_error": s.max_abs_error,
        }))
    }
    /// Weight is row-major [N,K], as in safetensors/torch Linear.
    pub fn load(&self, weight: &[f32], bias: &[f32], k: usize, n: usize) -> Result<FloatLinear> {
        self.load_with_activation(weight, bias, k, n, Activation::None)
    }
    pub fn load_with_activation(
        &self,
        weight: &[f32],
        bias: &[f32],
        k: usize,
        n: usize,
        activation: Activation,
    ) -> Result<FloatLinear> {
        ensure!(
            k.checked_mul(n) == Some(weight.len()) && bias.len() == n,
            "floating weight shape mismatch"
        );
        ensure!(
            bias.iter().all(|x| x.is_finite()),
            "nonfinite floating bias"
        );
        let b = self.device.0.lock().unwrap();
        let cfg = config(&b, k, n, 1, self.dtype, self.host_type, activation)?;
        let mut half = vec![0; weight.len()];
        for i in 0..k {
            for j in 0..n {
                let value = weight[j * k + i];
                half[i * n + j] = if self.dtype == RK_NPU_MM_BF16 {
                    let x = half::bf16::from_f32(value);
                    ensure!(x.is_finite(), "nonfinite/overflowed BF16 weight");
                    x.to_bits()
                } else {
                    let x = f16::from_f32(value);
                    ensure!(x.is_finite(), "nonfinite/overflowed FP16 weight");
                    x.to_bits()
                };
            }
        }
        let path = if b.options.tune {
            cache_directory(&b.options)?
        } else {
            None
        };
        let mut raw = ptr::null_mut();
        check(
            unsafe {
                rk_npu_mm_tuned_weights_create(
                    b.domain.raw,
                    &cfg,
                    half.as_ptr(),
                    (half.len() * 2) as u64,
                    path.as_ref().map_or(ptr::null(), |p| p.as_ptr()),
                    &mut raw,
                )
            },
            "create floating resident weights",
        )?;
        Ok(FloatLinear {
            weight: Handle::new(
                raw,
                rk_npu_mm_tuned_weights_free,
                "floating resident weights",
            )?,
            bias: bias.to_vec(),
            k,
            n,
            owner: self.clone(),
            activation,
        })
    }
}
impl FloatLinear {
    #[cfg(test)]
    #[allow(dead_code, reason = "Shared workspace inspection for model tests.")]
    pub(crate) fn prepared_workspace(&self) -> Option<(usize, usize)> {
        let work = self.owner.work.lock().unwrap();
        self.owner
            .prepared(&work, self.k, self.n, self.activation)
            .map(|w| (w.strategy.M as usize, w.workspace.raw as usize))
    }
    pub fn prepare(&self, rows: usize) -> Result<()> {
        let mut works = self.owner.work.lock().unwrap();
        self.prepare_in(&mut works, rows)
    }
    fn prepare_in(&self, works: &mut Workspaces, rows: usize) -> Result<()> {
        self.owner.prepare_for_weights(
            works,
            self.k,
            self.n,
            rows,
            self.activation,
            self.weight.raw,
        )
    }
    pub fn run(&self, input: &[f32], output: &mut [f32], rows: usize) -> Result<()> {
        ensure!(
            self.owner.host_type == RK_NPU_MM_HOST_F32,
            "Linear requires FP32 host IO"
        );
        self.run_typed(input, output, rows)?;
        if self.activation == Activation::GeluTanh {
            apply_gelu_tanh(output);
        }
        Ok(())
    }
    pub fn run_half(&self, input: &[u16], output: &mut [u16], rows: usize) -> Result<()> {
        ensure!(
            self.owner.host_type == RK_NPU_MM_HOST_STORAGE && self.owner.dtype == RK_NPU_MM_F16,
            "Linear requires FP16 storage IO"
        );
        self.run_typed(input, output, rows)?;
        if self.activation == Activation::GeluTanh {
            for value in output {
                *value = f16::from_f32(gelu_tanh(f16::from_bits(*value).to_f32())).to_bits();
            }
        }
        Ok(())
    }
    // Only the two typed entrypoints above choose host storage. The ABI accepts
    // either representation with byte lengths; preparation and execution agree.
    fn run_typed<T>(&self, input: &[T], output: &mut [T], rows: usize) -> Result<()> {
        ensure!(
            rows > 0
                && rows.checked_mul(self.k) == Some(input.len())
                && rows.checked_mul(self.n) == Some(output.len()),
            "floating Linear input/output shape mismatch"
        );
        let mut works = self.owner.work.lock().unwrap();
        self.prepare_in(&mut works, rows)?;
        let w = works
            .get(&self.owner.work_key(self.k, self.n, rows, self.activation))
            .unwrap();
        check(
            unsafe {
                rk_npu_mm_tuned_run_weights(
                    w.workspace.raw,
                    input.as_ptr().cast(),
                    std::mem::size_of_val(input) as u64,
                    self.weight.raw,
                    self.bias.as_ptr(),
                    output.as_mut_ptr().cast(),
                    std::mem::size_of_val(output) as u64,
                )
            },
            "floating Linear run",
        )
        .with_context(|| format!("floating Linear M={rows} K={} N={}", self.k, self.n))
    }
}

fn gelu_tanh(value: f32) -> f32 {
    let cubic = value * value * value;
    0.5 * value * (1.0 + (0.797_884_6 * (value + 0.044_715 * cubic)).tanh())
}

fn apply_gelu_tanh(values: &mut [f32]) {
    values
        .iter_mut()
        .for_each(|value| *value = gelu_tanh(*value));
}

#[cfg(test)]
mod activation_tests {
    use super::*;

    #[test]
    fn gelu_tanh_matches_reference_points() {
        assert_eq!(gelu_tanh(0.0), 0.0);
        assert!((gelu_tanh(1.0) - 0.841_192).abs() < 1e-5);
        assert!((gelu_tanh(-1.0) + 0.158_808).abs() < 1e-5);
    }
}
