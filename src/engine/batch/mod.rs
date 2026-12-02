//! Continuous batching on one model worker.
mod output;
mod request;
mod scheduler;

use super::{Engine, EngineInner, EngineStats, EngineUnavailable, Job, JobSender};
use crate::{
    model::{
        ModelOptions,
        batch::{self, BatchConfig},
    },
    progress::{GenerationProgress, Phase},
    text::TextCodec,
};
use anyhow::{Context, Result, ensure};
use std::{
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    thread,
};
use tokio::sync::{Notify, mpsc, watch};

pub(super) struct Sender {
    tx: mpsc::UnboundedSender<Queued>,
    kv_pool_tokens: usize,
    waiting: Arc<AtomicUsize>,
    next_id: AtomicU64,
    pub wake: Arc<Notify>,
}

struct Queued {
    id: u64,
    job: Job,
    waiting: WaitingCount,
}

// Track a request across the ingress channel and scheduler queue.
struct WaitingCount(Arc<AtomicUsize>);

impl Drop for WaitingCount {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

impl Sender {
    pub fn available(&self) -> bool {
        !self.tx.is_closed()
    }

    pub fn waiting(&self) -> usize {
        self.waiting.load(Ordering::Relaxed)
    }

    pub fn send(&self, mut job: Job) -> Result<()> {
        let prompt_tokens = job.input.tokens.len();
        ensure!(
            prompt_tokens < self.kv_pool_tokens,
            "prompt length {prompt_tokens} must be less than KV pool capacity {}",
            self.kv_pool_tokens
        );
        job.request.max_tokens = job
            .request
            .max_tokens
            .min(self.kv_pool_tokens - prompt_tokens);
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.waiting.fetch_add(1, Ordering::Relaxed);
        self.tx
            .send(Queued {
                id,
                job,
                waiting: WaitingCount(self.waiting.clone()),
            })
            .map_err(|_| EngineUnavailable)?;
        self.wake.notify_one();
        Ok(())
    }
}

impl Engine {
    pub fn start_batch(options: ModelOptions, config: BatchConfig) -> Result<Self> {
        Self::start_batch_with_cache_prompt(options, config, true)
    }

    pub(crate) fn start_batch_with_cache_prompt(
        mut options: ModelOptions,
        config: BatchConfig,
        cache_prompt: bool,
    ) -> Result<Self> {
        config.validate(&options)?;
        options.tune_search = false;
        let root = crate::model::enabled_config(&options.path)?;
        let sampling_defaults =
            crate::model::metadata::sampling_defaults(&options.path, Some(&root))?;
        let codec = Arc::new(TextCodec::from_config(&options.path, &root)?);
        let worker_codec = codec.clone();
        let (tx, rx) = mpsc::unbounded_channel();
        let wake = Arc::new(Notify::new());
        let worker_wake = wake.clone();
        let stats = Arc::new(RwLock::new(EngineStats::default()));
        let worker_stats = stats.clone();
        let shutdown = Arc::new(AtomicBool::new(false));
        let worker_shutdown = shutdown.clone();
        let (progress, _) = watch::channel(GenerationProgress::default());
        let worker_progress = progress.clone();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        let worker = thread::Builder::new()
            .name("rknpu-batch".into())
            .spawn(move || {
                let loaded = (|| -> Result<_> {
                    let runtime = tokio::runtime::Builder::new_current_thread()
                        .enable_time()
                        .build()?;
                    let model = batch::load_from_config(options, config, root)?;
                    Ok((runtime, model))
                })();
                let (runtime, model) = match loaded {
                    Ok(loaded) => loaded,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                let info = (model.info().clone(), model.capabilities().vision);
                let scheduler =
                    scheduler::Scheduler::new(model, &worker_codec, worker_stats, cache_prompt);
                let mut reporter = crate::progress::Reporter::new(worker_progress, "none");
                reporter.phase(Phase::Ready);
                if ready_tx.send(Ok(info)).is_ok() {
                    runtime.block_on(scheduler.run(rx, worker_wake, worker_shutdown.clone()));
                }
                if !worker_shutdown.swap(true, Ordering::AcqRel) {
                    reporter.phase(Phase::Error);
                }
            })?;
        let (info, supports_vision) = ready_rx
            .recv()
            .context("batch worker stopped during loading")??;
        Ok(Self {
            inner: Arc::new(EngineInner {
                supports_vision,
                sender: Some(JobSender::Batch(Sender {
                    tx,
                    kv_pool_tokens: config.kv_pool_tokens,
                    waiting: Arc::default(),
                    next_id: AtomicU64::new(1),
                    wake,
                })),
                info,
                sampling_defaults,
                codec,
                stats,
                active: Default::default(),
                shutdown,
                worker: Some(worker),
                user_boundaries: false,
                progress,
            }),
        })
    }
}
