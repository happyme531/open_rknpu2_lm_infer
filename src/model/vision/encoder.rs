#[cfg(feature = "model-minicpmv47")]
use super::minicpmv47;
use super::qwen35;
use super::storage::Element;
use crate::npu::Backend;
use crate::{
    model::{ModelOptions, VisionDtype, checkpoint::TensorStore},
    vision::{PreparedImage, VisionFamily},
};
use anyhow::{Context, Result, ensure};
use rayon::ThreadPool;
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

const CACHE_BYTES: usize = 32 * 1024 * 1024;
type Features = Arc<[f32]>;
pub(super) struct EncodeContext<'a> {
    pub pool: &'a ThreadPool,
    pub cancel: &'a AtomicBool,
    pub trace: &'a crate::model::trace::Trace,
    pub stages: StageTimer,
}
pub(super) struct StageTimer {
    last: Option<Instant>,
    totals: BTreeMap<&'static str, f64>,
}
impl StageTimer {
    fn new(enabled: bool) -> Self {
        Self {
            last: enabled.then(Instant::now),
            totals: BTreeMap::new(),
        }
    }
    pub(super) fn mark(&mut self, name: &'static str) {
        if let Some(previous) = self.last {
            let now = Instant::now();
            *self.totals.entry(name).or_default() +=
                now.duration_since(previous).as_secs_f64() * 1000.0;
            self.last = Some(now);
        }
    }
    fn finish(self) -> Option<BTreeMap<&'static str, f64>> {
        self.last.map(|_| self.totals)
    }
}
enum VisionWeights {
    Qwen35(Box<qwen35::Weights>),
    #[cfg(feature = "model-minicpmv47")]
    MiniCpmV47(Box<minicpmv47::Weights>),
}
pub struct Encoder {
    weights: VisionWeights,
    dtype: VisionDtype,
    cache: VecDeque<([u8; 32], Features)>,
    bytes: usize,
    trace: crate::model::trace::Trace,
    profile_ms: Option<BTreeMap<&'static str, f64>>,
    pub calls: usize,
    pub hits: usize,
    pub elapsed_ms: f64,
}
impl Encoder {
    pub fn load(options: &ModelOptions, store: &TensorStore, domain: u32) -> Result<Self> {
        let root = crate::model::read_config(&options.path)?;
        Self::load_cancellable(&root, options, store, domain, None)
    }
    pub(crate) fn load_cancellable(
        root: &serde_json::Value,
        options: &ModelOptions,
        store: &TensorStore,
        domain: u32,
        cancel: Option<&AtomicBool>,
    ) -> Result<Self> {
        let weights = match VisionFamily::from_config(root).context("unsupported vision encoder")? {
            VisionFamily::Qwen35 => VisionWeights::Qwen35(Box::new(qwen35::load(
                root, options, store, domain, cancel,
            )?)),
            #[cfg(feature = "model-minicpmv47")]
            VisionFamily::MiniCpmV47 => VisionWeights::MiniCpmV47(Box::new(
                minicpmv47::Weights::load(root, options, store, domain, cancel)?,
            )),
        };
        Ok(Self {
            weights,
            dtype: options.vision_dtype,
            cache: VecDeque::new(),
            bytes: 0,
            trace: crate::model::trace::Trace::from_environment()?,
            profile_ms: None,
            calls: 0,
            hits: 0,
            elapsed_ms: 0.0,
        })
    }
    /// Opt-in complete-encoder stage timings for diagnostic probes.
    pub fn enable_profiling(&mut self) {
        self.profile_ms = Some(BTreeMap::new());
    }
    pub fn profile_ms(&self) -> Option<&BTreeMap<&'static str, f64>> {
        self.profile_ms.as_ref()
    }
    /// Drop image features while retaining weights and prepared workspaces.
    pub fn clear_feature_cache(&mut self) {
        self.cache.clear();
        self.bytes = 0;
    }
    pub fn encode(
        &mut self,
        image: &PreparedImage,
        pool: &ThreadPool,
        cancel: &AtomicBool,
    ) -> Result<Features> {
        match self.dtype {
            VisionDtype::Fp16 => self.encode_with::<u16>(image, pool, cancel),
            VisionDtype::Fp32 => self.encode_with::<f32>(image, pool, cancel),
        }
    }
    fn encode_with<T: Element>(
        &mut self,
        image: &PreparedImage,
        pool: &ThreadPool,
        cancel: &AtomicBool,
    ) -> Result<Features> {
        ensure!(!cancel.load(Ordering::Relaxed), "generation cancelled");
        image.validate()?;
        if let Some(i) = self.cache.iter().position(|(id, _)| id == &image.identity) {
            let entry = self.cache.remove(i).unwrap();
            let features = entry.1.clone();
            self.cache.push_back(entry);
            self.hits += 1;
            return Ok(features);
        }
        let start = Instant::now();
        let mut ctx = EncodeContext {
            pool,
            cancel,
            trace: &self.trace,
            stages: StageTimer::new(self.profile_ms.is_some()),
        };
        let features = match &self.weights {
            VisionWeights::Qwen35(w) => w.encode::<T>(image, &mut ctx)?,
            #[cfg(feature = "model-minicpmv47")]
            VisionWeights::MiniCpmV47(w) => w.encode::<T>(image, &mut ctx)?,
        };
        // The language-model embedding interface consumes FP32 features.
        let features = T::output(features);
        ctx.stages.mark("features_widen");
        self.trace.save(0, -1, "vision_features", &features)?;
        ensure!(!cancel.load(Ordering::Relaxed), "generation cancelled");
        let features: Features = features.into();
        let size = features.len() * 4;
        while self.bytes + size > CACHE_BYTES {
            if let Some((_, old)) = self.cache.pop_front() {
                self.bytes -= old.len() * 4;
            } else {
                break;
            }
        }
        if size <= CACHE_BYTES {
            self.cache.push_back((image.identity, features.clone()));
            self.bytes += size;
        }
        self.calls += 1;
        ctx.stages.mark("finish");
        self.profile_ms = ctx.stages.finish();
        self.elapsed_ms += start.elapsed().as_secs_f64() * 1000.0;
        Ok(features)
    }
    pub(in crate::model) fn device(&self) -> &Backend {
        match &self.weights {
            VisionWeights::Qwen35(w) => &w.backend,
            #[cfg(feature = "model-minicpmv47")]
            VisionWeights::MiniCpmV47(w) => &w.backend,
        }
    }

    pub fn cache_bytes(&self) -> usize {
        self.bytes
    }
}
