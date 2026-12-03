use super::*;
use crate::engine::batch::{EngineUnavailable, Job, Sender, output::TIMEOUT};
use crate::{
    engine::{GenerationEvent, GenerationHandle, GenerationRequest, GenerationResult, Prompt},
    input::PreparedInput,
    model::{
        ModelInfo,
        batch::{
            AdmissionInput, AdmitPreview, AdmittedSlot, BatchCapabilities, BatchModel, SeqId, Span,
            StepError, StepOutput,
        },
    },
    sampling::SamplingParams,
};
use anyhow::Context;
use anyhow::anyhow;
use serde_json::{Value, json};
use std::sync::atomic::AtomicU64;
use std::time::{Duration, Instant};

struct Model {
    info: ModelInfo,
    positions: Vec<Option<usize>>,
    generations: Vec<u32>,
    logits: Vec<f32>,
    fail: Arc<AtomicBool>,
    pool_tokens: usize,
    pages: Vec<usize>,
    shared_first: bool,
    multi_prefill: usize,
    resets: usize,
    mixed: usize,
    reject_mixed_prefill: bool,
    reject_admission: Option<usize>,
    preparations: std::cell::Cell<usize>,
    before_encode: Option<Box<dyn FnOnce()>>,
}

impl Model {
    fn new(fail: Arc<AtomicBool>, reject_mixed_prefill: bool) -> Self {
        Self {
            info: ModelInfo {
                id: "test".into(),
                architecture: "test".into(),
                context: 128,
                vocab_size: 5,
                eos_tokens: vec![0],
            },
            positions: vec![None; 2],
            generations: vec![0; 2],
            logits: Vec::new(),
            fail,
            pool_tokens: 256,
            pages: vec![0; 2],
            shared_first: false,
            multi_prefill: 0,
            resets: 0,
            mixed: 0,
            reject_mixed_prefill,
            reject_admission: None,
            preparations: Default::default(),
            before_encode: None,
        }
    }
}

impl BatchModel for Model {
    fn encode_image(
        &mut self,
        _: &crate::vision::PreparedImage,
        _: &AtomicBool,
    ) -> Result<Arc<[f32]>> {
        self.before_encode.take().expect("unexpected image encode")();
        Ok(vec![1.0].into())
    }

    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn capabilities(&self) -> BatchCapabilities {
        BatchCapabilities {
            max_slots: self.positions.len(),
            max_rows: 4,
            max_span_rows: 4,
            vision: false,
            page_size: 4,
            kv_pool_tokens: self.pool_tokens,
        }
    }

    fn kv_free_blocks(&self) -> usize {
        let shared_refs = if self.shared_first {
            self.pages
                .iter()
                .filter(|&&n| n > 0)
                .count()
                .saturating_sub(1)
        } else {
            0
        };
        self.pool_tokens / 4 - (self.pages.iter().sum::<usize>() - shared_refs)
    }

    fn prepare_admission(&self, input: &PreparedInput, enabled: bool) -> AdmissionInput {
        self.preparations.set(self.preparations.get() + 1);
        AdmissionInput::new(input, 4, enabled)
    }

    fn preview_admit(&self, input: &AdmissionInput) -> AdmitPreview {
        AdmitPreview {
            hit_pages: 0,
            required_blocks: input.token_count().div_ceil(4),
            immediate_blocks: 1,
        }
    }

    fn admit(&mut self, input: &AdmissionInput) -> Result<Option<AdmittedSlot>, AdmitError> {
        if self.reject_admission == Some(input.token_count()) {
            return Err(AdmitError::Request(anyhow!("metadata allocation failed")));
        }
        if self.kv_free_blocks() == 0 {
            return Ok(None);
        }
        let Some(slot) = self.positions.iter().position(Option::is_none) else {
            return Ok(None);
        };
        self.positions[slot] = Some(0);
        self.pages[slot] = 1;
        self.generations[slot] += 1;
        Ok(Some(AdmittedSlot {
            seq: SeqId {
                slot: slot as u16,
                generation: self.generations[slot],
            },
            cached_tokens: 0,
            next_capture_at: None,
        }))
    }

    fn step_blocks_needed(&self, spans: &[(SeqId, usize)]) -> usize {
        spans
            .iter()
            .map(|&(seq, end)| {
                end.div_ceil(4)
                    .saturating_sub(self.pages[seq.slot as usize])
            })
            .sum()
    }

    fn release(&mut self, seq: SeqId) -> Result<()> {
        let slot = usize::from(seq.slot);
        assert_eq!(seq.generation, self.generations[slot]);
        assert!(self.positions[slot].take().is_some());
        self.pages[slot] = 0;
        self.resets += 1;
        Ok(())
    }

    fn execute_step(
        &mut self,
        spans: &[Span<'_>],
    ) -> std::result::Result<StepOutput<'_>, StepError> {
        if self.fail.load(Ordering::Acquire) {
            return Err(StepError::Device(anyhow!("test submit failure")));
        }
        if self.reject_mixed_prefill
            && spans.len() == 2
            && let Some(span) = spans.iter().find(|span| span.tokens.len() > 1)
        {
            return Err(StepError::Reservation(
                span.seq,
                anyhow!("page allocation failed"),
            ));
        }
        let rows = spans.iter().map(|span| span.tokens.len()).sum::<usize>();
        assert!(rows <= 4);
        self.mixed +=
            usize::from(spans.len() > 1 && spans.iter().any(|span| span.tokens.len() > 1));
        self.multi_prefill += usize::from(spans.iter().filter(|span| span.start == 0).count() > 1);
        let mut sequences = Vec::new();
        self.logits.clear();
        for span in spans {
            let slot = usize::from(span.seq.slot);
            assert_eq!(self.positions[slot], Some(span.start));
            assert_eq!(self.generations[slot], span.seq.generation);
            let end = span.start + span.tokens.len();
            self.positions[slot] = Some(end);
            self.pages[slot] = self.pages[slot].max(end.div_ceil(4));
            if span.logits {
                sequences.push(span.seq);
                self.logits.extend([-99.0, 1.0, 0.85, 0.75, -99.0]);
            }
        }
        assert!(self.pages.iter().sum::<usize>() <= self.pool_tokens / 4);
        StepOutput::new(rows, sequences, &self.logits, self.info.vocab_size)
            .map_err(StepError::Device)
    }

    fn stats(&self) -> Value {
        json!({"preparations": self.preparations.get(), "resets": self.resets, "mixed": self.mixed, "multi_prefill": self.multi_prefill})
    }
}

fn submit(
    sender: &Sender,
    prompt: usize,
    max_tokens: usize,
    seed: u64,
    stops: &[&str],
) -> Result<GenerationHandle> {
    let (events_tx, events) = mpsc::channel(1);
    let cancel = Arc::new(AtomicBool::new(false));
    let tokens = vec![4; prompt];
    sender.send(Job {
        preserve_tool_markers: false,
        input: PreparedInput::text(tokens.clone()),
        request: GenerationRequest {
            prompt: Prompt::Tokens(tokens),
            max_tokens,
            sampling: SamplingParams {
                seed: Some(seed),
                temperature: 1.,
                ..SamplingParams::default()
            },
            stop: stops.iter().map(|s| (*s).to_owned()).collect(),
            cache_prompt: None,
        },
        events: events_tx,
        cancel: cancel.clone(),
        queued: Instant::now(),
    })?;
    Ok(GenerationHandle { events, cancel })
}

async fn finish(mut handle: GenerationHandle) -> Result<GenerationResult> {
    let mut text = String::new();
    while let Some(event) = handle.events.recv().await {
        match event {
            GenerationEvent::Token(piece) => text.push_str(&piece),
            GenerationEvent::Finished(result) => {
                assert_eq!(result.text, text);
                return Ok(result);
            }
            GenerationEvent::Error(error) => return Err(anyhow!("{error}")),
        }
    }
    Err(anyhow!("stream closed before finishing"))
}

async fn until(condition: impl Fn() -> bool) {
    tokio::time::timeout(Duration::from_secs(3), async {
        while !condition() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("scheduler state deadline");
}

async fn exercise(
    setup: impl FnOnce(&mut Model),
    pool_tokens: usize,
    test: impl AsyncFnOnce(&Sender, &Arc<RwLock<EngineStats>>, Arc<AtomicBool>) -> Result<()>,
) -> Result<()> {
    let (_dir, codec) = crate::engine::tests::codec()?;
    let (tx, rx) = mpsc::unbounded_channel();
    let sender = Sender {
        tx,
        kv_pool_tokens: pool_tokens,
        waiting: Arc::default(),
        wake: Arc::default(),
        next_id: AtomicU64::new(1),
    };
    let stats = Arc::new(RwLock::new(EngineStats::default()));
    let shutdown = Arc::new(AtomicBool::new(false));
    let fail = Arc::new(AtomicBool::new(false));
    let mut model = Model::new(fail.clone(), false);
    setup(&mut model);
    model.pool_tokens = pool_tokens;
    let scheduler = Scheduler::new(Box::new(model), &codec, stats.clone(), true);
    let client = async {
        let outcome =
            tokio::time::timeout(Duration::from_secs(5), test(&sender, &stats, fail)).await;
        shutdown.store(true, Ordering::Release);
        sender.wake.notify_one();
        outcome.context("test client timed out")?
    };
    let (_, outcome) = tokio::join!(
        scheduler.run(rx, sender.wake.clone(), shutdown.clone()),
        client
    );
    outcome
}

#[tokio::test]
async fn mixed_requests_keep_seed_and_stops_independent() -> Result<()> {
    exercise(
        |_| {},
        256,
        async |sender, stats, _| {
            let baseline = finish(submit(sender, 1, 12, 7, &[])?).await?;
            let a = submit(sender, 1, 12, 7, &[])?;
            let b = submit(sender, 11, 12, 8, &[])?;
            let (a, b) = tokio::try_join!(finish(a), finish(b))?;
            assert_eq!(a.text, baseline.text);
            assert_ne!(a.text, b.text);
            assert_eq!(a.cached_tokens, 0);
            assert_eq!(b.completion_tokens, 12);
            {
                let stats = stats.read().unwrap();
                assert!(stats.diagnostics["mixed"].as_u64().unwrap() > 0);
                assert_eq!(stats.serving.tokens.prefill, 13);
                assert_eq!(stats.serving.tokens.decode, 33);
            }
            let a = submit(sender, 1, 12, 7, &["A", "B", "C"])?;
            let b = submit(sender, 11, 12, 8, &[])?;
            let (a, b) = tokio::try_join!(finish(a), finish(b))?;
            assert_eq!(a.finish_reason, "stop");
            assert_eq!(a.text, "");
            assert_eq!(b.finish_reason, "length");
            assert_eq!(b.completion_tokens, 12);
            assert_eq!(
                finish(submit(sender, 1, 0, 7, &[])?)
                    .await?
                    .completion_tokens,
                0
            );
            Ok(())
        },
    )
    .await
}

#[tokio::test]
async fn page_reservation_failure_preserves_the_other_decode() -> Result<()> {
    exercise(
        |m| m.reject_mixed_prefill = true,
        256,
        async |sender, _, _| {
            let baseline = finish(submit(sender, 1, 12, 7, &[])?).await?;
            let decoding = submit(sender, 1, 12, 7, &[])?;
            let prefill = submit(sender, 11, 12, 8, &[])?;
            let (decoded, rejected) = tokio::join!(finish(decoding), finish(prefill));
            assert_eq!(decoded?.text, baseline.text);
            assert!(
                rejected
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("page allocation failed")
            );
            Ok(())
        },
    )
    .await
}

#[tokio::test]
async fn backpressure_and_cancellation_free_only_their_slots() -> Result<()> {
    exercise(
        |_| {},
        256,
        async |sender, stats, _| {
            let slow = submit(sender, 1, 100, 42, &[])?;
            let fast = submit(sender, 1, 100, 42, &[])?;
            until(|| stats.read().unwrap().serving.blocked == 2).await;
            let queued = submit(sender, 4, 8, 42, &[])?;
            let cancelled = (0..8)
                .map(|seed| submit(sender, 4, 8, seed, &[]))
                .collect::<Result<Vec<_>>>()?;
            assert_eq!(sender.waiting(), 9);
            until(|| stats.read().unwrap().serving.waiting == 9).await;
            drop(cancelled);
            until(|| sender.waiting() == 1).await;
            drop(fast);
            let result = finish(queued).await?;
            assert_eq!(result.completion_tokens, 8);
            until(|| stats.read().unwrap().serving.blocked == 1).await;
            drop(slow);
            until(|| stats.read().unwrap().serving.active == 0).await;
            assert_eq!(stats.read().unwrap().diagnostics["resets"], 3);
            Ok(())
        },
    )
    .await
}

#[tokio::test]
async fn device_failure_closes_admission_and_ends_active_and_waiting_streams() -> Result<()> {
    exercise(
        |_| {},
        256,
        async |sender, stats, fail| {
            let slow = submit(sender, 1, 100, 7, &[])?;
            let fast = submit(sender, 1, 100, 8, &[])?;
            until(|| stats.read().unwrap().serving.blocked == 2).await;
            let queued = submit(sender, 4, 8, 42, &[])?;
            fail.store(true, Ordering::Release);
            let inspect = async |mut handle: GenerationHandle| {
                while let Some(event) = handle.events.recv().await {
                    if let GenerationEvent::Error(error) = event {
                        assert!(error.contains("test submit failure"));
                        return Ok(());
                    }
                }
                Err(anyhow!("poisoned stream lacked a terminal error"))
            };
            tokio::try_join!(inspect(fast), inspect(slow), inspect(queued))?;
            assert!(!sender.available());
            assert!(
                matches!(submit(sender, 4, 8, 42, &[]), Err(err) if err.is::<EngineUnavailable>())
            );
            assert_eq!(sender.waiting(), 0);
            Ok(())
        },
    )
    .await
}

#[tokio::test]
async fn tight_pool_replays_history_without_resampling_or_double_emission() -> Result<()> {
    exercise(
        |_| {},
        16,
        async |sender, stats, _| {
            let first = finish(submit(sender, 2, 20, 7, &[])?).await?;
            let second = finish(submit(sender, 2, 20, 13, &[])?).await?;
            assert_eq!(first.completion_tokens, 14);
            assert_eq!(first.finish_reason, "length");
            assert!(submit(sender, 16, 1, 7, &[]).is_err());
            let a = submit(sender, 2, 20, 7, &[])?;
            let b = submit(sender, 2, 20, 13, &[])?;
            let (a, b) = tokio::try_join!(finish(a), finish(b))?;
            for (res, baseline) in [(a, first), (b, second)] {
                assert_eq!(res.text, baseline.text);
                assert_eq!(res.completion_tokens, 14);
                assert_eq!(res.prompt_tokens, 2);
                assert_eq!(res.finish_reason, "length");
            }
            let stats = stats.read().unwrap();
            assert_eq!(stats.diagnostics["batch"]["preemptions"], 1);
            assert!(
                stats.diagnostics["batch"]["admit_deferred_kv"]
                    .as_u64()
                    .unwrap()
                    > 0
            );
            assert!(
                (1..=8).contains(
                    &stats.diagnostics["batch"]["recomputed_rows"]
                        .as_u64()
                        .unwrap()
                )
            );
            assert!(stats.diagnostics["multi_prefill"].as_u64().unwrap() > 0);
            Ok(())
        },
    )
    .await
}

/// The youngest prefill owns only an immutable page shared with both older
/// decodes. Releasing it yields no blocks, so the next-youngest must also move.
#[tokio::test]
async fn shared_only_victim_replans_and_waiting_streams_are_reaped() -> Result<()> {
    let (_dir, codec) = crate::engine::tests::codec()?;
    let (tx, mut rx) = mpsc::unbounded_channel();
    let sender = Sender {
        tx,
        kv_pool_tokens: 16,
        waiting: Arc::default(),
        wake: Arc::default(),
        next_id: AtomicU64::new(1),
    };
    let mut model = Model::new(Arc::default(), false);
    model.pool_tokens = 12;
    // First block shared by all. Slots 0 and 1 each have one more private block.
    model.positions = vec![Some(8), Some(8), Some(4)];
    model.generations = vec![1; 3];
    model.pages = vec![2, 2, 1];
    model.shared_first = true;
    let mut scheduler = Scheduler::new(Box::new(model), &codec, Arc::default(), false);
    let mut clients = Vec::new();
    for (slot, len) in [8, 8, 6].into_iter().enumerate() {
        clients.push(submit(&sender, len, 8, 7, &[])?);
        let pending = Waiting::new(rx.try_recv()?, sender.wake.clone());
        let admitted = AdmittedSlot {
            seq: SeqId {
                slot: slot as u16,
                generation: 1,
            },
            cached_tokens: 0,
            next_capture_at: None,
        };
        let mut r = pending
            .admit(admitted, false, &codec, &scheduler.info)
            .map_err(|_| anyhow!("request initialization"))?;
        r.position = if slot == 2 { 4 } else { 8 };
        if slot < 2 {
            r.sample(&[-99., 1., 0.85, 0.75, -99.], &[], Instant::now())?;
            r.outbox.flush(Instant::now());
        }
        scheduler.active[slot] = Some(r);
    }
    let plan = scheduler.plan()?;
    assert_eq!(scheduler.metrics.preemptions, 2);
    assert_eq!(plan.iter().map(|w| w.slot).collect::<Vec<_>>(), [0]);
    assert_eq!(scheduler.waiting.len(), 2);
    assert_eq!(sender.waiting(), 2);
    // No other worker ticks run here. Fill the output channel on the victim
    // at the front so its deadline must be serviced while it has no slot.
    let req = scheduler.waiting.front_mut().unwrap().resumed().unwrap();
    assert_eq!(req.id, 2);
    for _ in 0..2 {
        req.outbox.push(GenerationEvent::Token("blocked".into()))?;
    }
    let now = Instant::now();
    req.outbox.flush(now);
    assert!(req.outbox.deadline().is_some());
    drop(clients.pop()); // younger prefill cancels while waiting
    scheduler.reap(now)?;
    assert_eq!(sender.waiting(), 1);
    scheduler.reap(now + TIMEOUT)?;
    assert!(scheduler.waiting.is_empty());
    assert_eq!(sender.waiting(), 0);
    Ok(())
}

fn add_image(input: &mut PreparedInput) {
    input.images.push(Arc::new(crate::vision::PreparedImage {
        identity: [1; 32],
        data: crate::vision::PreparedImageData::Qwen35 {
            grid: [1, 2, 2],
            patches: vec![0.; 4 * 1536].into(),
        },
    }));
    input.image_spans.push(crate::input::VisualSpan {
        start: 0,
        image_index: 0,
        feature_offset: 0,
        tokens: 1,
    });
}

#[tokio::test]
async fn ready_text_reaches_client_before_image_encode() -> Result<()> {
    let (_dir, codec) = crate::engine::tests::codec()?;
    let (tx, mut rx) = mpsc::unbounded_channel();
    let sender = Sender {
        tx,
        kv_pool_tokens: 16,
        waiting: Arc::default(),
        wake: Arc::default(),
        next_id: AtomicU64::new(1),
    };
    let _text = submit(&sender, 1, 1, 7, &[])?;
    let _image = submit(&sender, 1, 1, 7, &[])?;
    let mut text = rx.try_recv()?;
    let mut image = rx.try_recv()?;
    add_image(&mut image.job.input);
    let (events, mut client) = mpsc::channel(2);
    text.job.events = events;
    let mut model = Model::new(Arc::default(), false);
    model.before_encode = Some(Box::new(move || {
        assert!(matches!(client.try_recv(), Ok(GenerationEvent::Token(_))));
        assert!(matches!(
            client.try_recv(),
            Ok(GenerationEvent::Finished(_))
        ));
    }));
    let mut scheduler = Scheduler::new(Box::new(model), &codec, Arc::default(), false);
    for queued in [text, image] {
        scheduler
            .waiting
            .push_back(Waiting::new(queued, sender.wake.clone()));
    }
    let plan = scheduler.plan()?;
    scheduler.execute(&plan)?;
    assert!(scheduler.encode_one_image()?);
    Ok(())
}

#[tokio::test]
async fn repeatedly_preempted_request_keeps_history_and_original_usage() -> Result<()> {
    let (_dir, codec) = crate::engine::tests::codec()?;
    let (tx, mut rx) = mpsc::unbounded_channel();
    let sender = Sender {
        tx,
        kv_pool_tokens: 16,
        waiting: Arc::default(),
        wake: Arc::default(),
        next_id: AtomicU64::new(1),
    };
    let running = submit(&sender, 2, 4, 9, &[])?;
    let reference = submit(&sender, 2, 4, 9, &[])?;
    let info = Model::new(Arc::default(), false).info;
    let mut streams = vec![];
    for interruptions in [2, 0] {
        let mut queued = rx.try_recv()?;
        queued.job.input.next_position = 1;
        queued.job.input.positions = vec![[0; 3]; 2];
        add_image(&mut queued.job.input);
        let mut waiting = Waiting::new(queued, sender.wake.clone());
        let mut encodes = 0;
        for generation in 0..=interruptions {
            let slot = AdmittedSlot {
                seq: SeqId {
                    slot: 0,
                    generation,
                },
                cached_tokens: if generation == 0 { 0 } else { 2 },
                next_capture_at: None,
            };
            let mut req = waiting
                .admit(slot, false, &codec, &info)
                .map_err(|_| anyhow!("admission failed"))?;
            if let Some(index) = req.needs_vision() {
                req.encoded_images[index] = Some(vec![1.0].into());
                encodes += 1;
            }
            assert_eq!(encodes, 1);
            assert!(req.encoded_images[0].is_some());
            assert_eq!(req.input.next_position, req.input.tokens.len() - 1);
            loop {
                let embeddings = req.embeddings(1);
                let span = req.span(1, &embeddings);
                let logits = span.logits;
                req.advance(1, 0., Instant::now());
                if logits {
                    req.sample(&[-99., 1., 0.85, 0.75, -99.], &[], Instant::now())?;
                    if !req.is_complete() {
                        assert_eq!(
                            req.input.positions.last(),
                            Some(&[req.input.tokens.len() - 2; 3])
                        );
                    }
                    if generation < interruptions {
                        break;
                    }
                }
                if req.is_complete() {
                    break;
                }
            }
            if generation == interruptions {
                streams.push(req.finish(Instant::now()));
                break;
            }
            waiting = req.detach_for_preempt();
        }
    }
    let relay = async {
        while !streams.is_empty() {
            streams.retain_mut(|s| s.flush(Instant::now()) && s.blocked());
            tokio::task::yield_now().await;
        }
    };
    let (a, b, _) = tokio::join!(finish(running), finish(reference), relay);
    let (a, b) = (a?, b?);
    assert_eq!((a.prompt_tokens, a.completion_tokens), (2, 4));
    assert_eq!(a.cached_tokens, 0);
    assert_eq!(a.text, b.text);
    Ok(())
}

#[tokio::test]
async fn resume_only_counts_previously_unseen_prompt_rows_as_cached() -> Result<()> {
    let (_dir, codec) = crate::engine::tests::codec()?;
    let (tx, mut rx) = mpsc::unbounded_channel();
    let sender = Sender {
        tx,
        kv_pool_tokens: 16,
        waiting: Arc::default(),
        wake: Arc::default(),
        next_id: AtomicU64::new(1),
    };
    let _client = submit(&sender, 10, 4, 9, &[])?;
    let info = Model::new(Arc::default(), false).info;
    let mut waiting = Waiting::new(rx.try_recv()?, sender.wake.clone());
    for (generation, hit, expect) in [(1, 4, 4), (2, 8, 7), (3, 4, 7)] {
        let admitted = AdmittedSlot {
            seq: SeqId {
                slot: 0,
                generation,
            },
            cached_tokens: hit,
            next_capture_at: None,
        };
        let mut r = waiting
            .admit(admitted, true, &codec, &info)
            .map_err(|_| anyhow!("admission failed"))?;
        assert_eq!(r.cached_tokens, expect);
        r.advance(1, 0., Instant::now());
        waiting = r.detach_for_preempt();
    }
    Ok(())
}

#[tokio::test]
async fn replay_waits_for_its_full_history_across_prefill_chunks() -> Result<()> {
    let (_dir, codec) = crate::engine::tests::codec()?;
    let (tx, mut rx) = mpsc::unbounded_channel();
    let sender = Sender {
        tx,
        kv_pool_tokens: 20,
        waiting: Arc::default(),
        wake: Arc::default(),
        next_id: AtomicU64::new(1),
    };
    let mut model = Model::new(Arc::default(), false);
    model.pool_tokens = sender.kv_pool_tokens;
    let mut scheduler = Scheduler::new(Box::new(model), &codec, Arc::default(), true);
    scheduler.caps.max_span_rows = 1;

    // Each known input needs three four-token pages. There are five pages.
    let _first = submit(&sender, 9, 1, 7, &[])?;
    scheduler
        .waiting
        .push_back(Waiting::new(rx.try_recv()?, sender.wake.clone()));
    let _second = submit(&sender, 8, 2, 9, &[])?;
    let mut replay = Waiting::new(rx.try_recv()?, sender.wake.clone())
        .admit(
            AdmittedSlot {
                seq: SeqId {
                    slot: 1,
                    generation: 0,
                },
                cached_tokens: 0,
                next_capture_at: None,
            },
            true,
            &codec,
            &scheduler.info,
        )
        .map_err(|_| anyhow!("admission failed"))?;
    replay.advance(8, 0., Instant::now());
    replay.sample(&[-99., 1., 0.85, 0.75, -99.], &[], Instant::now())?;
    replay.outbox.flush(Instant::now());
    scheduler.waiting.push_back(replay.detach_for_preempt());

    let _short = submit(&sender, 1, 1, 3, &[])?;
    scheduler
        .waiting
        .push_back(Waiting::new(rx.try_recv()?, sender.wake.clone()));

    for _ in 0..9 {
        let plan = scheduler.plan()?;
        assert_eq!(plan.iter().map(|w| w.slot).collect::<Vec<_>>(), [0]);
        assert_eq!(scheduler.waiting.len(), 2);
        scheduler.execute(&plan)?;
    }
    assert_eq!(scheduler.model.kv_free_blocks(), 2);
    scheduler.reap(Instant::now())?;
    let plan = scheduler.plan()?;
    assert_eq!(plan.len(), 2);
    assert_eq!(scheduler.active[0].as_ref().unwrap().id, 2);
    assert!(scheduler.waiting.is_empty());
    // Each admission allocates only its initial private page.
    assert_eq!(scheduler.model.kv_free_blocks(), 3);
    assert_eq!(scheduler.metrics.recomputed_rows, 0);
    assert_eq!(scheduler.metrics.admit_deferred_kv, 9);
    assert_eq!(scheduler.model.stats()["preparations"], 3);
    Ok(())
}

#[tokio::test]
async fn rolled_back_admission_rejects_one_stream_and_keeps_serving() -> Result<()> {
    exercise(
        |m| m.reject_admission = Some(11),
        256,
        async |sender, _, _| {
            let baseline = finish(submit(sender, 1, 12, 7, &[])?).await?;
            let decoding = submit(sender, 1, 12, 7, &[])?;
            let rejected = submit(sender, 11, 3, 8, &[])?;
            let next = submit(sender, 2, 3, 8, &[])?;
            let (a, b, c) = tokio::join!(finish(decoding), finish(rejected), finish(next));
            assert_eq!(a?.text, baseline.text);
            assert!(
                b.unwrap_err()
                    .to_string()
                    .contains("metadata allocation failed")
            );
            assert_eq!(c?.completion_tokens, 3);
            assert!(sender.available());
            Ok(())
        },
    )
    .await
}
