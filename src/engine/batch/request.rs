use super::{Queued, WaitingCount, output::Outbox};
use crate::{
    engine::{GeneratedText, GenerationEvent, GenerationResult, Job},
    input::PreparedInput,
    model::{
        ModelInfo,
        batch::{AdmissionInput, AdmittedSlot, BatchModel, EmbeddedSlice, SeqId, Span},
    },
    sampling::{Sampler, SamplingParams},
    text::TextCodec,
};
use anyhow::Result;
use serde_json::json;
use std::{
    cell::OnceCell,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};
use tokio::sync::Notify;

pub(super) struct NewRequest {
    pub id: u64,
    pub input: PreparedInput,
    sampling: SamplingParams,
    max_tokens: usize,
    stop: Vec<String>,
    cache_prompt: Option<bool>,
    preserve_tool_markers: bool,
    queued: Instant,
    pub outbox: Outbox,
    _waiting: WaitingCount,
}

impl NewRequest {
    pub fn new(queued: Queued, wake: Arc<Notify>) -> Self {
        let Queued { id, job, waiting } = queued;
        let Job {
            preserve_tool_markers,
            input,
            request,
            events,
            cancel,
            queued,
        } = job;
        Self {
            id,
            input,
            sampling: request.sampling,
            max_tokens: request.max_tokens,
            stop: request.stop,
            cache_prompt: request.cache_prompt,
            preserve_tool_markers,
            queued,
            outbox: Outbox::new(events, cancel, wake),
            _waiting: waiting,
        }
    }

    fn start<'a>(
        self,
        codec: &'a TextCodec,
        info: &ModelInfo,
        cache_enabled: bool,
    ) -> std::result::Result<Request<'a>, Outbox> {
        let sampler = Sampler::new(self.sampling, info.vocab_size, &self.input.tokens);
        let output = GeneratedText::new(
            codec,
            self.preserve_tool_markers,
            self.max_tokens,
            self.stop,
        );
        let (sampler, output) = match sampler.and_then(|sampler| Ok((sampler, output?))) {
            Ok(pair) => pair,
            Err(error) => {
                let mut outbox = self.outbox;
                outbox.error(format!("{error:#}"));
                return Err(outbox);
            }
        };
        Ok(Request {
            id: self.id,
            seq: None,
            prompt_len: self.input.tokens.len(),
            waiting_count: self._waiting.0.clone(),
            cache_enabled,
            encoded_images: vec![None; self.input.images.len()],
            vision_ms: 0.,
            input: self.input,
            queued: self.queued,
            admitted: Instant::now(),
            outbox: self.outbox,
            sampler,
            output,
            position: 0,
            cached_tokens: 0,
            next_capture_at: None,
            replay_until: 0,
            last_admitted: Instant::now(),
            ttft_ms: None,
            last_emit: None,
            itl_ms: Vec::new(),
            prefill_ms: 0.,
            decode_ms: 0.,
            first_decode: None,
        })
    }
}

pub(super) struct Waiting<'a> {
    state: WaitingState<'a>,
    lookup: OnceCell<AdmissionInput>,
}

enum WaitingState<'a> {
    New(Box<NewRequest>),
    Resumed(Box<Request<'a>>, WaitingCount),
}

impl<'a> Waiting<'a> {
    pub fn new(queued: Queued, wake: Arc<Notify>) -> Self {
        Self {
            state: WaitingState::New(Box::new(NewRequest::new(queued, wake))),
            lookup: OnceCell::new(),
        }
    }

    pub fn admission(&self, model: &dyn BatchModel, enabled: bool) -> &AdmissionInput {
        self.lookup
            .get_or_init(|| model.prepare_admission(self.input(), enabled))
    }

    #[cfg(test)]
    pub(super) fn resumed(&mut self) -> Option<&mut Request<'a>> {
        match &mut self.state {
            WaitingState::Resumed(req, _) => Some(req),
            _ => None,
        }
    }

    fn input(&self) -> &PreparedInput {
        match &self.state {
            WaitingState::New(new) => &new.input,
            WaitingState::Resumed(req, _) => &req.input,
        }
    }

    pub fn cache_enabled(&self, default: bool) -> bool {
        match &self.state {
            WaitingState::New(new) => new.cache_prompt.unwrap_or(default),
            WaitingState::Resumed(req, _) => req.cache_enabled,
        }
    }

    pub fn outbox(&self) -> &Outbox {
        match &self.state {
            WaitingState::New(new) => &new.outbox,
            WaitingState::Resumed(req, _) => &req.outbox,
        }
    }

    pub fn alive(&mut self, now: Instant) -> bool {
        match &mut self.state {
            WaitingState::New(new) => !new.outbox.cancelled(),
            WaitingState::Resumed(req, _) => req.outbox.flush(now),
        }
    }

    pub fn into_outbox(self) -> Outbox {
        match self.state {
            WaitingState::New(new) => new.outbox,
            WaitingState::Resumed(req, _) => req.outbox,
        }
    }

    pub fn admit(
        self,
        slot: AdmittedSlot,
        cache_enabled: bool,
        codec: &'a TextCodec,
        info: &ModelInfo,
    ) -> std::result::Result<Request<'a>, Outbox> {
        let mut request = match self.state {
            WaitingState::New(new) => new.start(codec, info, cache_enabled)?,
            WaitingState::Resumed(req, _count) => *req,
        };
        // Only newly skipped original prompt rows contribute to per-request
        // usage. Hits covering replayed or generated rows are worker metrics.
        request.cached_tokens += slot
            .cached_tokens
            .min(request.prompt_len)
            .saturating_sub(request.replay_until);
        request.seq = Some(slot.seq);
        request.position = slot.cached_tokens;
        request.last_admitted = Instant::now();
        request.next_capture_at = slot.next_capture_at;
        Ok(request)
    }
}

pub(super) struct Request<'a> {
    pub encoded_images: Vec<Option<Arc<[f32]>>>,
    pub vision_ms: f64,
    pub id: u64,
    seq: Option<SeqId>,
    prompt_len: usize,
    waiting_count: Arc<AtomicUsize>,
    cache_enabled: bool,
    pub last_admitted: Instant,
    pub input: PreparedInput,
    queued: Instant,
    admitted: Instant,
    pub outbox: Outbox,
    sampler: Sampler,
    output: GeneratedText<'a>,
    pub position: usize,
    pub cached_tokens: usize,
    pub next_capture_at: Option<usize>,
    pub replay_until: usize,
    ttft_ms: Option<f64>,
    last_emit: Option<Instant>,
    itl_ms: Vec<f64>,
    prefill_ms: f64,
    decode_ms: f64,
    first_decode: Option<Instant>,
}

impl<'a> Request<'a> {
    pub fn seq(&self) -> SeqId {
        self.seq.expect("active request")
    }

    pub fn detach_for_preempt(mut self) -> Waiting<'a> {
        self.replay_until = self.replay_until.max(self.position);
        self.position = 0;
        self.seq = None;
        self.next_capture_at = None;
        self.waiting_count.fetch_add(1, Ordering::Relaxed);
        let count = WaitingCount(self.waiting_count.clone());
        Waiting {
            state: WaitingState::Resumed(Box::new(self), count),
            lookup: OnceCell::new(),
        }
    }

    pub fn is_prefill(&self) -> bool {
        !(self.position + 1 == self.input.tokens.len() && self.output.generated() > 0)
    }

    pub fn prefill_remaining(&self) -> usize {
        self.input.tokens.len() - self.position
    }

    pub fn is_complete(&self) -> bool {
        self.position == self.input.tokens.len() && self.output.reason().is_some()
    }

    pub fn needs_vision(&self) -> Option<usize> {
        self.input
            .image_spans
            .iter()
            .find(|s| s.end() > self.position && self.encoded_images[s.image_index].is_none())
            .map(|s| s.image_index)
    }

    pub fn embeddings(&self, rows: usize) -> Vec<EmbeddedSlice<'_>> {
        self.input
            .image_spans
            .iter()
            .filter_map(|span| {
                let first = self.position.max(span.start);
                let last = (self.position + rows).min(span.end());
                if first >= last {
                    return None;
                }
                let image = &self.input.images[span.image_index];
                let values = self.encoded_images[span.image_index]
                    .as_ref()
                    .expect("planned image is encoded");
                let h = values.len() / image.tokens();
                let offset = span.feature_offset + first - span.start;
                Some(EmbeddedSlice {
                    row_offset: first - self.position,
                    rows: last - first,
                    image_id: image.identity,
                    image_token_offset: offset,
                    values: &values[offset * h..(offset + last - first) * h],
                })
            })
            .collect()
    }

    pub fn span<'r>(&'r self, rows: usize, embeddings: &'r [EmbeddedSlice<'r>]) -> Span<'r> {
        let end = self.position + rows;
        Span {
            seq: self.seq(),
            start: self.position,
            tokens: &self.input.tokens[self.position..end],
            positions: &self.input.positions[self.position..end],
            embeddings,
            logits: end == self.input.tokens.len() && self.output.reason().is_none(),
        }
    }

    pub fn advance(&mut self, rows: usize, step_ms: f64, now: Instant) {
        if self.is_prefill() {
            self.prefill_ms += step_ms;
        } else {
            self.decode_ms += step_ms;
        }
        self.position += rows;
        if self.position == self.input.tokens.len() {
            self.first_decode.get_or_insert(now);
        }
    }

    fn emit(&mut self, output: String, now: Instant) -> Result<()> {
        if output.is_empty() {
            return Ok(());
        }
        self.ttft_ms
            .get_or_insert_with(|| (now - self.queued).as_secs_f64() * 1000.);
        if let Some(last) = self.last_emit.replace(now)
            && last != now
        {
            self.itl_ms.push((now - last).as_secs_f64() * 1000.);
        }
        self.outbox.push(GenerationEvent::Token(output))
    }

    pub fn sample(&mut self, logits: &[f32], eos: &[u32], now: Instant) -> Result<()> {
        let token = self.sampler.sample(logits)?;
        if let Some(piece) = self.output.push(token, eos, &mut self.sampler)? {
            self.emit(piece, now)?;
        }
        if self.output.reason().is_none() {
            self.input.tokens.push(token);
            self.input.positions.push([self.input.next_position; 3]);
            self.input.next_position += 1;
        }
        Ok(())
    }

    pub fn finish(mut self, now: Instant) -> Outbox {
        let tail = self.output.flush();
        if let Err(error) = self.emit(tail, now) {
            self.outbox.error(format!("{error:#}"));
            return self.outbox;
        }
        self.itl_ms.sort_by(f64::total_cmp);
        let percentile = |p: f64| {
            let index = (self.itl_ms.len() as f64 * p).ceil() as usize;
            self.itl_ms.get(index.saturating_sub(1)).copied()
        };
        let completion_tokens = self.output.generated();
        let finish_reason = self.output.reason().unwrap().into();
        let slot = self.seq().slot;
        let result = GenerationResult {
            text: self.output.into_text(),
            finish_reason,
            prompt_tokens: self.prompt_len,
            completion_tokens,
            cached_tokens: self.cached_tokens,
            timings: json!({
                "queue_ms": (self.admitted - self.queued).as_secs_f64() * 1000.,
                "prefill_ms": self.prefill_ms,
                "vision_ms": self.vision_ms,
                "ttft_ms": self.ttft_ms,
                "decode_ms": self.first_decode.map(|first| (now - first).as_secs_f64() * 1000.),
                "decode_model_ms": self.decode_ms,
                "itl_p50_ms": percentile(0.50), "itl_p95_ms": percentile(0.95),
                "itl_max_ms": self.itl_ms.last(), "itl_samples": self.itl_ms.len(),
                "generation_ms": (now - self.queued).as_secs_f64() * 1000.,
            }),
            stats: json!({"request_id": self.id, "slot": slot, "target_consumed_tokens": self.position}),
        };
        tracing::info!(request_id = self.id, slot = slot, prompt_tokens = result.prompt_tokens, cached_tokens = result.cached_tokens,
            completion_tokens = result.completion_tokens, timings = %result.timings, "batch generation finished");
        if let Err(error) = self.outbox.push(GenerationEvent::Finished(result)) {
            self.outbox.error(format!("{error:#}"));
        }
        self.outbox
    }
}
