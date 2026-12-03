use super::{
    Queued,
    output::Outbox,
    request::{Request, Waiting},
};
use crate::{
    engine::{EngineStats, ServingSnapshot, ServingTokens},
    model::{
        ModelInfo,
        batch::{AdmitError, BatchCapabilities, BatchModel, StepError},
    },
    text::TextCodec,
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::{Notify, mpsc};

struct Planned {
    slot: usize,
    rows: usize,
    prefill: bool,
}

#[derive(Default)]
struct Metrics {
    steps: u64,
    preemptions: u64,
    admit_deferred_kv: u64,
    recomputed_rows: u64,
    tokens: ServingTokens,
    prefill_ms: f64,
    decode_ms: f64,
    mixed_ms: f64,
    vision_ms: f64,
    last: Value,
    refills: u64,
    refill_ms: f64,
    refill_max_ms: f64,
}

impl Metrics {
    fn record(&mut self, plan: &[Planned], rows: usize, bucket: usize, ms: f64) {
        let decode = plan.iter().filter(|work| !work.prefill).count();
        let prefill = rows - decode;
        self.steps += 1;
        self.tokens.prefill += prefill as u64;
        self.tokens.decode += decode as u64;
        match (prefill, decode) {
            (0, _) => self.decode_ms += ms,
            (_, 0) => self.prefill_ms += ms,
            _ => self.mixed_ms += ms,
        }
        self.last = json!({"rows": rows, "m_bucket": bucket,
            "prefill_rows": prefill, "decode_rows": decode, "elapsed_ms": ms});
    }
}

pub(super) struct Scheduler<'a> {
    model: Box<dyn BatchModel>,
    codec: &'a TextCodec,
    caps: BatchCapabilities,
    info: ModelInfo,
    active: Vec<Option<Request<'a>>>,
    waiting: VecDeque<Waiting<'a>>,
    terminal: Vec<Outbox>,
    prefill_cursor: usize,
    vision_cursor: usize,
    metrics: Metrics,
    stats: Arc<RwLock<EngineStats>>,
    last_model_stats: Instant,
    refill_started: Vec<Option<Instant>>,
    cache_prompt: bool,
}

impl<'a> Scheduler<'a> {
    pub fn new(
        model: Box<dyn BatchModel>,
        codec: &'a TextCodec,
        stats: Arc<RwLock<EngineStats>>,
        cache_prompt: bool,
    ) -> Self {
        let caps = model.capabilities();
        let info = model.info().clone();
        let active = (0..caps.max_slots).map(|_| None).collect();
        let mut scheduler = Self {
            model,
            codec,
            caps,
            info,
            active,
            waiting: VecDeque::new(),
            terminal: Vec::new(),
            prefill_cursor: 0,
            vision_cursor: 0,
            metrics: Metrics::default(),
            stats,
            last_model_stats: Instant::now(),
            refill_started: vec![None; caps.max_slots],
            cache_prompt,
        };
        scheduler.publish(true);
        scheduler
    }

    fn publish(&mut self, refresh_model: bool) {
        let serving = ServingSnapshot {
            tokens: self.metrics.tokens,
            active: self.active.iter().flatten().count() as u64,
            blocked: self
                .active
                .iter()
                .flatten()
                .filter(|request| request.outbox.blocked())
                .count() as u64,
            parallel: self.caps.max_slots as u64,
            waiting: self.waiting.len() as u64,
            speculation: "none",
        };
        let model_stats = (refresh_model
            || self.last_model_stats.elapsed() >= Duration::from_secs(1))
        .then(|| {
            self.last_model_stats = Instant::now();
            self.model.stats()
        });
        let mut stats = self.stats.write().unwrap();
        if let Some(model_stats) = model_stats {
            stats.diagnostics = model_stats;
        }
        stats.serving = serving;
        stats.diagnostics["batch"] = json!({
            "parallel": serving.parallel,
            "active": serving.active,
            "blocked": serving.blocked,
            "waiting": serving.waiting,
            "terminal": self.terminal.len(),
            "admit_deferred_kv": self.metrics.admit_deferred_kv, "preemptions": self.metrics.preemptions, "recomputed_rows": self.metrics.recomputed_rows,
            "steps": self.metrics.steps, "prefill_rows": serving.tokens.prefill, "cached_rows": serving.tokens.cached, "decode_rows": serving.tokens.decode,
            "prefill_step_ms": self.metrics.prefill_ms, "decode_step_ms": self.metrics.decode_ms,
            "mixed_step_ms": self.metrics.mixed_ms, "vision_ms": self.metrics.vision_ms, "last_step": self.metrics.last,
            "slot_refills": self.metrics.refills, "slot_refill_ms": self.metrics.refill_ms,
            "slot_refill_max_ms": self.metrics.refill_max_ms,
        });
    }

    fn retire(&mut self, slot: usize, error: Option<String>, now: Instant) -> Result<()> {
        let request = self.active[slot].take().unwrap();
        self.refill_started[slot] = (!self.waiting.is_empty()).then(Instant::now);
        let completed = request.is_complete() && !request.outbox.cancelled();
        let released = self.model.release(request.seq());
        let error = released
            .as_ref()
            .err()
            .map(|err| format!("batch device failure: {err:#}"))
            .or(error);
        if let Some(message) = error {
            let mut outbox = request.outbox;
            outbox.error(message);
            self.terminal.push(outbox);
        } else if completed {
            self.terminal.push(request.finish(now));
        }
        released
    }

    fn reap(&mut self, now: Instant) -> Result<bool> {
        self.waiting.retain_mut(|request| request.alive(now));
        let mut released = false;
        for slot in 0..self.active.len() {
            if let Some(request) = &mut self.active[slot]
                && (!request.outbox.flush(now) || request.is_complete())
            {
                self.retire(slot, None, now)?;
                released = true;
            }
        }
        Ok(released)
    }

    fn preempt(&mut self) -> Result<()> {
        ensure!(
            self.active.iter().flatten().count() > 1,
            "single request exceeds KV pool capacity"
        );
        // Keep a runnable sequence when all its peers are stalled on output.
        // Otherwise the same victim could replay up to the same page boundary
        // on each tick until the slow client drains.
        let runnable = self
            .active
            .iter()
            .flatten()
            .filter(|r| !r.outbox.blocked())
            .count();
        let slot = self
            .active
            .iter()
            .flatten()
            .filter(|r| runnable != 1 || r.outbox.blocked())
            .max_by_key(|r| (r.is_prefill(), r.last_admitted))
            .unwrap()
            .seq()
            .slot as usize;
        let free_blocks_before = self.model.kv_free_blocks();
        self.model
            .release(self.active[slot].as_ref().unwrap().seq())?;
        let request = self.active[slot].take().unwrap();
        tracing::info!(
            request_id = request.id,
            slot,
            position = request.position,
            is_prefill = request.is_prefill(),
            free_blocks_before,
            free_blocks_after = self.model.kv_free_blocks(),
            active_after = self.active.iter().flatten().count(),
            waiting_after = self.waiting.len() + 1,
            "batch request preempted"
        );
        self.waiting.push_front(request.detach_for_preempt());
        self.metrics.preemptions += 1;
        Ok(())
    }

    /// Append the largest span that fits both the remaining row and block budgets.
    fn plan_slot(
        &self,
        slot: usize,
        remaining: &mut usize,
        available: &mut usize,
        plan: &mut Vec<Planned>,
    ) {
        let r = self.active[slot].as_ref().unwrap();
        let mut rows = r
            .prefill_remaining()
            .min(*remaining)
            .min(self.caps.max_span_rows);
        if let Some(boundary) = r.next_capture_at {
            debug_assert!(boundary > r.position);
            rows = rows.min(boundary - r.position);
        }
        let end = r.position + rows;
        let need = self.model.step_blocks_needed(&[(r.seq(), end)]);
        if need > *available {
            let last_page = end.div_ceil(self.caps.page_size) - (need - *available);
            rows = (last_page * self.caps.page_size).saturating_sub(r.position);
        }
        if rows > 0 {
            plan.push(Planned {
                slot,
                rows,
                prefill: r.is_prefill(),
            });
            *remaining -= rows;
            *available -= need.min(*available);
        }
    }

    fn plan(&mut self) -> Result<Vec<Planned>> {
        let mut preempted = false;
        loop {
            let mut plan = Vec::with_capacity(self.caps.max_slots);
            let mut ends = Vec::new();
            for (slot, r) in self.active.iter().enumerate() {
                if let Some(r) = r
                    && !r.outbox.blocked()
                    && !r.is_prefill()
                {
                    ends.push((r.seq(), r.position + 1));
                    plan.push(Planned {
                        slot,
                        rows: 1,
                        prefill: false,
                    });
                }
            }
            let needed = self.model.step_blocks_needed(&ends);
            let Some(mut available) = self.model.kv_free_blocks().checked_sub(needed) else {
                self.preempt()?;
                preempted = true;
                continue;
            };
            let mut remaining = self.caps.max_rows - plan.len();
            let cursor = self.prefill_cursor;
            let mut runnable_prefill = false;
            for offset in 0..self.active.len() {
                if remaining == 0 {
                    break;
                }
                let slot = (cursor + offset) % self.active.len();
                if let Some(r) = &self.active[slot]
                    && !r.outbox.blocked()
                    && r.needs_vision().is_none()
                    && r.is_prefill()
                {
                    runnable_prefill = true;
                    let before = remaining;
                    self.plan_slot(slot, &mut remaining, &mut available, &mut plan);
                    if remaining < before {
                        self.prefill_cursor = (slot + 1) % self.active.len();
                    }
                }
            }
            if plan.is_empty() && runnable_prefill {
                self.preempt()?;
                preempted = true;
                continue;
            }
            if !preempted {
                self.admit_new(&mut remaining, &mut available, &mut plan)?;
            }
            return Ok(plan);
        }
    }

    fn admit_new(
        &mut self,
        remaining: &mut usize,
        available: &mut usize,
        plan: &mut Vec<Planned>,
    ) -> Result<()> {
        if *remaining == 0 || self.waiting.is_empty() || self.active.iter().all(Option::is_some) {
            return Ok(());
        }
        // Protect the remaining chunks of already-admitted inputs, including
        // replay. Their known ends include every span planned for this tick.
        let known_ends: Vec<_> = self
            .active
            .iter()
            .flatten()
            .map(|r| (r.seq(), r.input.tokens.len()))
            .collect();
        let mut admission_budget = self
            .model
            .kv_free_blocks()
            .saturating_sub(self.model.step_blocks_needed(&known_ends));
        while *remaining > 0 && self.active.iter().any(Option::is_none) {
            let Some(index) = self.waiting.iter().position(|w| !w.outbox().blocked()) else {
                break;
            };
            if admission_budget == 0 {
                self.metrics.admit_deferred_kv += 1;
                break;
            }
            let waiting = &self.waiting[index];
            let enabled = waiting.cache_enabled(self.cache_prompt);
            let input = waiting.admission(self.model.as_ref(), enabled);
            let preview = self.model.preview_admit(input);
            if preview.required_blocks > admission_budget {
                self.metrics.admit_deferred_kv += 1;
                break;
            }
            let admitted = match self.model.admit(input) {
                Ok(Some(admitted)) => admitted,
                Ok(None) => break,
                Err(AdmitError::Request(error)) => {
                    let mut outbox = self.waiting.remove(index).unwrap().into_outbox();
                    outbox.error(format!("batch admission failed: {error:#}"));
                    self.terminal.push(outbox);
                    continue;
                }
                Err(AdmitError::Worker(error)) => return Err(error),
            };
            let seq = admitted.seq;
            let hits = admitted.cached_tokens;
            let slot = usize::from(seq.slot);
            let waiting = self.waiting.remove(index).unwrap();
            match waiting.admit(admitted, enabled, self.codec, &self.info) {
                Ok(request) => {
                    self.active[slot] = Some(request);
                    admission_budget -= preview.required_blocks;
                    *available -= preview.immediate_blocks;
                    self.metrics.tokens.cached += hits as u64;
                    if self.active[slot].as_ref().unwrap().needs_vision().is_none() {
                        self.plan_slot(slot, remaining, available, plan);
                    }
                    if let Some(start) = self.refill_started[slot].take() {
                        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                        self.metrics.refills += 1;
                        self.metrics.refill_ms += elapsed;
                        self.metrics.refill_max_ms = self.metrics.refill_max_ms.max(elapsed);
                    }
                }
                Err(outbox) => {
                    self.model.release(seq)?;
                    self.terminal.push(outbox);
                }
            }
        }
        Ok(())
    }

    fn encode_one_image(&mut self) -> Result<bool> {
        for offset in 0..self.active.len() {
            let slot = (self.vision_cursor + offset) % self.active.len();
            let Some(i) = self.active[slot].as_ref().and_then(Request::needs_vision) else {
                continue;
            };
            // Deliver decoder output, including Finished, before the synchronous ViT call.
            let now = Instant::now();
            if self.reap(now)? {
                self.publish(true);
            }
            self.flush_terminal(now);
            let Some(r) = &mut self.active[slot] else {
                continue;
            };
            if r.outbox.cancelled() {
                continue;
            }
            let start = Instant::now();
            let result = self
                .model
                .encode_image(&r.input.images[i], r.outbox.cancel_flag());
            let ms = start.elapsed().as_secs_f64() * 1000.;
            self.metrics.vision_ms += ms;
            r.vision_ms += ms;
            match result {
                Ok(features) => r.encoded_images[i] = Some(features),
                Err(error) if error.is::<crate::npu::DeviceFailure>() => return Err(error),
                Err(_) if r.outbox.cancelled() => (),
                Err(error) => self.retire(
                    slot,
                    Some(format!("image encoding failed: {error:#}")),
                    Instant::now(),
                )?,
            }
            self.vision_cursor = (slot + 1) % self.active.len();
            return Ok(true);
        }
        Ok(false)
    }

    fn flush_terminal(&mut self, now: Instant) {
        self.terminal
            .retain_mut(|outbox| outbox.flush(now) && outbox.blocked());
    }

    fn execute(&mut self, plan: &[Planned]) -> Result<()> {
        let start = Instant::now();
        let slices: Vec<_> = plan
            .iter()
            .map(|work| {
                self.active[work.slot]
                    .as_ref()
                    .unwrap()
                    .embeddings(work.rows)
            })
            .collect();
        let spans: Vec<_> = plan
            .iter()
            .zip(&slices)
            .map(|(work, embeddings)| {
                self.active[work.slot]
                    .as_ref()
                    .unwrap()
                    .span(work.rows, embeddings)
            })
            .collect();
        let result = self.model.execute_step(&spans);
        let now = Instant::now();
        let ms = (now - start).as_secs_f64() * 1000.;
        let out = match result {
            Ok(out) => out,
            Err(StepError::Reservation(seq, error)) => {
                ensure!(
                    spans.iter().any(|span| span.seq == seq),
                    "reservation failed for an unplanned sequence"
                );
                self.retire(
                    usize::from(seq.slot),
                    Some(format!("batch KV reservation failed: {error:#}")),
                    now,
                )?;
                return Ok(());
            }
            Err(StepError::Rejected(error)) => {
                let message = format!("batch step rejected: {error:#}");
                for work in plan {
                    self.retire(work.slot, Some(message.clone()), now)?;
                }
                return Ok(());
            }
            Err(StepError::Device(error)) => return Err(error),
        };
        ensure!(
            out.rows == spans.iter().map(|span| span.tokens.len()).sum::<usize>()
                && out
                    .logits_rows()
                    .map(|(seq, _)| seq)
                    .eq(spans.iter().filter(|span| span.logits).map(|span| span.seq)),
            "model step returned logits for the wrong batch"
        );
        self.metrics.record(plan, out.rows, out.bucket, ms);
        for &(seq, next) in &out.next_capture_at {
            self.active[seq.slot as usize]
                .as_mut()
                .unwrap()
                .next_capture_at = next;
        }
        for work in plan {
            let r = self.active[work.slot].as_mut().unwrap();
            self.metrics.recomputed_rows +=
                r.replay_until.saturating_sub(r.position).min(work.rows) as u64;
            r.advance(work.rows, ms, now);
        }
        let mut errors = Vec::new();
        for (id, logits) in out.logits_rows() {
            let slot = usize::from(id.slot);
            let request = self.active[slot].as_mut().unwrap();
            debug_assert_eq!(request.seq(), id);
            if !request.outbox.cancelled()
                && let Err(error) = request.sample(logits, &self.info.eos_tokens, now)
            {
                errors.push((slot, format!("{error:#}")));
            }
        }
        for (slot, message) in errors {
            self.retire(slot, Some(message), now)?;
        }
        Ok(())
    }

    fn poison(
        &mut self,
        error: anyhow::Error,
        rx: &mut mpsc::UnboundedReceiver<Queued>,
        wake: &Arc<Notify>,
    ) {
        rx.close();
        let message = format!("batch device failure: {error:#}");
        tracing::error!("{message}");
        for request in self.active.iter_mut().filter_map(Option::take) {
            let mut output = request.outbox;
            output.error(message.clone());
            self.terminal.push(output);
        }
        while let Ok(queued) = rx.try_recv() {
            self.waiting.push_back(Waiting::new(queued, wake.clone()));
        }
        while let Some(waiting) = self.waiting.pop_front() {
            let mut outbox = waiting.into_outbox();
            outbox.error(message.clone());
            self.terminal.push(outbox);
        }
        self.publish(false);
    }

    pub async fn run(
        mut self,
        mut rx: mpsc::UnboundedReceiver<Queued>,
        wake: Arc<Notify>,
        shutdown: Arc<AtomicBool>,
    ) {
        while !shutdown.load(Ordering::Acquire) {
            // Let capacity and cancellation notifications run between device steps.
            tokio::task::yield_now().await;
            // A continuous stream of arrivals must leave time for active requests.
            for _ in 0..rx.len() {
                let Ok(queued) = rx.try_recv() else { break };
                self.waiting.push_back(Waiting::new(queued, wake.clone()));
            }
            let now = Instant::now();
            let preemptions = self.metrics.preemptions;
            let (released, plan) = match self
                .reap(now)
                .and_then(|released| Ok((released, self.plan()?)))
            {
                Ok(result) => result,
                Err(error) => {
                    self.poison(error, &mut rx, &wake);
                    continue;
                }
            };
            self.flush_terminal(now);
            if self.waiting.is_empty() {
                self.refill_started.fill(None);
            }
            self.publish(
                released
                    || preemptions != self.metrics.preemptions
                    || plan.is_empty() && self.active.iter().all(Option::is_none),
            );
            if !plan.is_empty()
                && let Err(error) = self.execute(&plan)
            {
                self.poison(error, &mut rx, &wake);
                continue;
            }
            let encoded = match self.encode_one_image() {
                Ok(encoded) => encoded,
                Err(error) => {
                    self.poison(error, &mut rx, &wake);
                    continue;
                }
            };
            if encoded || !plan.is_empty() || preemptions != self.metrics.preemptions {
                continue;
            }
            let deadline = self
                .active
                .iter()
                .flatten()
                .map(|r| &r.outbox)
                .chain(self.waiting.iter().map(Waiting::outbox))
                .chain(&self.terminal)
                .filter_map(Outbox::deadline)
                .min();
            if let Some(deadline) = deadline {
                tokio::select! {
                    _ = wake.notified() => (),
                    _ = tokio::time::sleep_until(deadline.into()) => (),
                }
            } else {
                wake.notified().await;
            }
        }
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
