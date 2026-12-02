use super::kv_pool::{CheckpointPages, PageHasher};
use super::*;

pub(in crate::model) trait BatchState {
    fn position(&self) -> usize;
    fn rope_position(&self) -> usize;
    fn set_position(&mut self, position: usize);
    fn reset(&mut self) -> Result<()>;
    fn advance(&mut self, span: &Span<'_>);
    fn visit_kv(&self, visit: impl FnMut(&Attention) -> Result<()>) -> Result<()>;
    fn reserve(&mut self, end: usize) -> Result<()> {
        self.visit_kv(|cache| cache.reserve(end))
    }
    fn trim_reservation(&mut self) -> Result<()> {
        self.visit_kv(Attention::trim_reservation)
    }
}

fn seal_layers(state: &impl BatchState, page: usize) -> Result<Vec<crate::npu::AttentionPage>> {
    let mut handles = Vec::new();
    state.visit_kv(|layer| {
        handles.push(layer.seal_page(page)?);
        Ok(())
    })?;
    Ok(handles)
}

pub(in crate::model) trait Checkpoints<S> {
    fn enabled(&self) -> bool {
        true
    }
    fn allows_kv_caching(&self) -> bool {
        self.enabled()
    }
    fn lookup(&self, blocks: &KvBlockManager, hashes: &[BlockHash]) -> Vec<BlockId>;
    /// Return a one-based page number for a new shared branch checkpoint.
    fn begin(&mut self, hashes: &[BlockHash], hit_pages: usize) -> Option<usize>;
    fn restore(&mut self, state: &mut S, hash: BlockHash) -> Result<()>;
    fn capture(
        &mut self,
        state: &S,
        path: &[BlockHash],
        shared: bool,
        previous_decode: Option<BlockHash>,
        bind: impl FnOnce() -> Result<CheckpointPages>,
    ) -> Result<()>;
    fn stats(&self) -> Option<Value>;
}

impl<S> Checkpoints<S> for () {
    fn enabled(&self) -> bool {
        false
    }
    fn allows_kv_caching(&self) -> bool {
        true
    }
    fn lookup(&self, blocks: &KvBlockManager, hashes: &[BlockHash]) -> Vec<BlockId> {
        blocks.lookup(hashes)
    }
    fn begin(&mut self, _: &[BlockHash], _: usize) -> Option<usize> {
        None
    }
    fn restore(&mut self, _: &mut S, _: BlockHash) -> Result<()> {
        Ok(())
    }
    fn capture(
        &mut self,
        _: &S,
        _: &[BlockHash],
        _: bool,
        _: Option<BlockHash>,
        _: impl FnOnce() -> Result<CheckpointPages>,
    ) -> Result<()> {
        Ok(())
    }
    fn stats(&self) -> Option<Value> {
        None
    }
}

#[derive(Default)]
struct Slot {
    generation: u32,
    blocks: Vec<BlockId>,
    cache: Option<CachePath>,
}

struct CachePath {
    hashes: Vec<BlockHash>,
    tail: PageHasher,
    prompt_pages: usize,
    branch_page: Option<(usize, BlockHash)>,
    previous_decode: Option<BlockHash>,
}

impl CachePath {
    fn next_capture(&self, position: usize, tile: usize) -> Option<usize> {
        self.branch_page
            .into_iter()
            .map(|(page, _)| page)
            .chain([self.prompt_pages])
            .map(|page| page * tile)
            .filter(|&p| p > position)
            .min()
    }
}

pub(in crate::model) struct SeqPool<S, C = ()> {
    slots: Vec<S>,
    ledger: Vec<Slot>,
    context: usize,
    tile: usize,
    config: Option<BatchConfig>,
    blocks: KvBlockManager,
    checkpoints: C,
    poisoned: bool,
    resets: u64,
    reset_ms: f64,
    max_reset_ms: f64,
}

impl<S> SeqPool<S> {
    pub fn new(states: Vec<S>, context: usize, tile: usize, config: Option<BatchConfig>) -> Self {
        Self::with_checkpoints(states, context, tile, config, ())
    }
}

impl<S, C> SeqPool<S, C> {
    pub fn with_checkpoints(
        slots: Vec<S>,
        context: usize,
        tile: usize,
        config: Option<BatchConfig>,
        checkpoints: C,
    ) -> Self {
        let ledger = (0..config.map_or(0, |c| c.slots))
            .map(|_| Slot::default())
            .collect();
        Self {
            slots,
            ledger,
            context,
            tile,
            config,
            checkpoints,
            blocks: KvBlockManager::new(config.map_or(0, |c| c.kv_pool_tokens / tile)),
            poisoned: false,
            resets: 0,
            reset_ms: 0.0,
            max_reset_ms: 0.0,
        }
    }

    pub fn single(&self) -> &S {
        &self.slots[0]
    }
    pub fn single_mut(&mut self) -> &mut S {
        &mut self.slots[0]
    }
    pub fn states(&self) -> impl Iterator<Item = &S> {
        self.slots.iter()
    }
    pub fn reset_stats(&self) -> Value {
        json!({"slot_resets": self.resets, "slot_reset_ms": self.reset_ms, "slot_reset_max_ms": self.max_reset_ms})
    }
}

impl<S: BatchState, C: Checkpoints<S>> SeqPool<S, C> {
    fn slot(&self, id: SeqId) -> Result<usize> {
        let slot = usize::from(id.slot);
        let entry = self.ledger.get(slot).context("invalid sequence slot")?;
        ensure!(
            entry.generation == id.generation && !entry.blocks.is_empty(),
            "stale sequence or free slot"
        );
        Ok(slot)
    }

    fn hashes<'a>(&self, input: &'a AdmissionInput) -> Option<&'a [BlockHash]> {
        if self.tile == input.page_size && self.checkpoints.allows_kv_caching() {
            input.hashes.as_deref()
        } else {
            None
        }
    }

    fn probe(&self, input: &AdmissionInput) -> Vec<BlockId> {
        let Some(hashes) = self.hashes(input) else {
            return vec![];
        };
        let max_hit = input.tokens.saturating_sub(1) / self.tile;
        self.checkpoints.lookup(&self.blocks, &hashes[..max_hit])
    }

    fn rollback_admission(&mut self, slot: usize, error: anyhow::Error) -> AdmitError {
        match self.slots[slot].reset() {
            Ok(()) => AdmitError::Request(error),
            Err(reset) => {
                self.poisoned = true;
                AdmitError::Worker(
                    reset.context(format!("reset after failed admission ({error:#})")),
                )
            }
        }
    }

    fn admit(&mut self, input: &AdmissionInput) -> Result<Option<AdmittedSlot>, AdmitError> {
        if self.poisoned {
            return Err(AdmitError::Worker(anyhow::anyhow!(
                "batch model is poisoned"
            )));
        }
        if input.tokens == 0
            || input.tokens
                > self
                    .context
                    .min(self.config.expect("batch model").kv_pool_tokens)
        {
            return Err(AdmitError::Request(anyhow::anyhow!(
                "invalid admission length"
            )));
        }
        let Some(slot) = self.ledger.iter().position(|entry| entry.blocks.is_empty()) else {
            return Ok(None);
        };
        let mut blocks = self.probe(input);
        if self
            .blocks
            .admission(&blocks, input.tokens.div_ceil(self.tile))
            .immediate_blocks
            > self.blocks.free_blocks()
        {
            return Ok(None);
        }
        let hit_pages = blocks.len();
        let position = hit_pages * self.tile;
        let hashes = self.hashes(input);
        let state = &mut self.slots[slot];
        if hit_pages > 0 {
            let mut layer = 0;
            let attach = state.visit_kv(|cache| {
                let handles: Vec<_> = blocks
                    .iter()
                    .map(|&id| &self.blocks.pages(id)[layer])
                    .collect();
                layer += 1;
                cache.attach_pages(&handles)
            });
            if let Err(error) = attach {
                return Err(self.rollback_admission(slot, error));
            }
        }
        state.set_position(position);
        let cache = if let Some(hashes) = hashes {
            let branch_page = self
                .checkpoints
                .begin(hashes, hit_pages)
                .map(|page| (page, hashes[page - 1]));
            if hit_pages > 0
                && let Err(error) = self.checkpoints.restore(state, hashes[hit_pages - 1])
            {
                return Err(self.rollback_admission(slot, error));
            }
            let prompt_pages = hashes.len();
            // The admission suffix is a lookup hint. Publish only what forward
            // actually consumed, including when a caller supplies a new suffix.
            let hashes = hashes[..hit_pages].to_vec();
            let tail = PageHasher::new(hashes.last().copied(), self.tile);
            Some(CachePath {
                prompt_pages,
                hashes,
                branch_page,
                tail,
                previous_decode: None,
            })
        } else {
            None
        };
        if cache.is_some() {
            self.blocks.record_admit(hit_pages > 0);
        }
        self.blocks.activate(&blocks);
        blocks.push(self.blocks.allocate_private());
        let entry = &mut self.ledger[slot];
        entry.generation = entry.generation.wrapping_add(1);
        entry.blocks = blocks;
        entry.cache = cache;
        Ok(Some(AdmittedSlot {
            seq: SeqId {
                slot: slot as u16,
                generation: entry.generation,
            },
            cached_tokens: position,
            next_capture_at: self.next_capture_at(slot),
        }))
    }

    fn next_capture_at(&self, slot: usize) -> Option<usize> {
        if !self.checkpoints.enabled() {
            return None;
        }
        self.ledger[slot]
            .cache
            .as_ref()?
            .next_capture(self.slots[slot].position(), self.tile)
    }

    fn release(&mut self, seq: SeqId) -> Result<()> {
        let slot = self.slot(seq)?;
        let start = Instant::now();
        if let Err(error) = self.slots[slot].reset() {
            self.poisoned = true;
            return Err(error);
        }
        let entry = &mut self.ledger[slot];
        self.blocks.release(&entry.blocks);
        entry.blocks.clear();
        entry.cache = None;
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        self.resets += 1;
        self.reset_ms += elapsed;
        self.max_reset_ms = self.max_reset_ms.max(elapsed);
        Ok(())
    }

    fn blocks_needed(&self, spans: &[(SeqId, usize)]) -> usize {
        spans
            .iter()
            .map(|(seq, end)| {
                end.div_ceil(self.tile)
                    .saturating_sub(self.ledger[usize::from(seq.slot)].blocks.len())
            })
            .sum()
    }

    fn reserve(&mut self, layout: &StepLayout<'_, '_>) -> StepResult<()> {
        let mut prev = Vec::with_capacity(layout.spans.len());
        for placed in &layout.spans {
            let slot = placed.slot;
            let end = placed.span.start + placed.span.tokens.len();
            let table = &mut self.ledger[slot].blocks;
            let needed = end.div_ceil(self.tile).saturating_sub(table.len());
            prev.push((slot, table.len()));
            let result = if needed <= self.blocks.free_blocks() {
                table.extend((0..needed).map(|_| self.blocks.allocate_private()));
                self.slots[slot].reserve(end)
            } else {
                Err(anyhow::anyhow!("insufficient KV blocks for step"))
            };
            if let Err(error) = result {
                for (slot, keep) in prev {
                    // Trim all layers of the failing span as well: reserve may have
                    // allocated several pages before reporting a device error.
                    if let Err(rollback) = self.slots[slot].trim_reservation() {
                        self.poisoned = true;
                        return Err(StepError::Device(
                            rollback.context("roll back KV reservation"),
                        ));
                    }
                    let table = &mut self.ledger[slot].blocks;
                    self.blocks.release(&table[keep..]);
                    table.truncate(keep);
                }
                return Err(StepError::Reservation(placed.span.seq, error));
            }
        }
        Ok(())
    }

    fn commit(&mut self, placed: &PlacedSpan<'_, '_>) -> Result<()> {
        self.slots[placed.slot].advance(placed.span);
        match self.publish_pages(placed) {
            Err(error) if error.is::<crate::npu::PageSealNoMemory>() => {
                // Forward has committed. Keep the live KV and logits, and
                // stop publishing this sequence until its slot is released.
                self.ledger[placed.slot].cache = None;
                tracing::warn!(slot = placed.slot, position = self.slots[placed.slot].position(), %error,
                    "prefix cache publication disabled for sequence");
                Ok(())
            }
            result => result,
        }
    }

    fn publish_pages(&mut self, placed: &PlacedSpan<'_, '_>) -> Result<()> {
        let state = &self.slots[placed.slot];
        let span = placed.span;
        let entry = &mut self.ledger[placed.slot];
        let Some(cache) = &mut entry.cache else {
            return Ok(());
        };
        let end = state.position();
        for i in span.start..end {
            let page = i / self.tile;
            let offset = i - span.start;
            let image = span
                .embeddings
                .iter()
                .find(|s| (s.row_offset..s.row_offset + s.rows).contains(&offset))
                .map(|s| (s.image_id, s.image_token_offset + (offset - s.row_offset)));
            cache
                .tail
                .append(span.tokens[offset], span.positions[offset], image);
            if (i + 1).is_multiple_of(self.tile) {
                let hash = cache.tail.finish();
                cache.hashes.push(hash);
                cache.tail = PageHasher::new(Some(hash), self.tile);
                if !self.checkpoints.enabled() {
                    self.blocks
                        .publish(entry.blocks[page], hash, || seal_layers(state, page))?;
                }
            }
        }
        let page = end / self.tile;
        if self.checkpoints.enabled() && end.is_multiple_of(self.tile) {
            let shared = cache.branch_page == Some((page, cache.hashes[page - 1]));
            let decode = page > cache.prompt_pages;
            if shared || page == cache.prompt_pages || decode {
                self.checkpoints.capture(
                    state,
                    &cache.hashes[..page],
                    shared,
                    if decode { cache.previous_decode } else { None },
                    || {
                        self.blocks
                            .bind_checkpoint(&entry.blocks[..page], |i| seal_layers(state, i))
                    },
                )?;
                if decode {
                    cache.previous_decode = Some(cache.hashes[page - 1]);
                }
            }
        }
        Ok(())
    }
    pub fn layout<'a, 'input>(
        &self,
        spans: &'a [Span<'input>],
        chunk: usize,
        vocab: usize,
        vision: Option<(usize, usize)>,
    ) -> StepResult<StepLayout<'a, 'input>> {
        if self.poisoned {
            return Err(StepError::Device(anyhow::anyhow!(
                "batch model is poisoned"
            )));
        }
        let validate = || -> Result<StepLayout<'a, 'input>> {
            let config = self.config.expect("batch model");
            ensure!(
                !spans.is_empty() && spans.len() <= config.slots,
                "invalid span count"
            );
            let mut total = 0;
            let mut used = [false; 256];
            let mut placed = Vec::with_capacity(spans.len());
            for span in spans {
                let slot = self.slot(span.seq)?;
                let limit = self.context.min(config.kv_pool_tokens);
                ensure!(
                    !std::mem::replace(&mut used[slot], true),
                    "duplicate sequence in step"
                );
                let seq = &self.slots[slot];
                let len = span.tokens.len();
                ensure!(
                    span.start == seq.position(),
                    "span starts at the wrong sequence position"
                );
                ensure!(
                    (1..=chunk).contains(&len) && len <= limit.saturating_sub(span.start),
                    "span exceeds sequence or ubatch capacity"
                );
                ensure!(
                    span.tokens.iter().all(|&t| (t as usize) < vocab),
                    "span token outside vocabulary"
                );
                ensure!(span.positions.len() == len, "span position count mismatch");
                if let Some((hidden, max_pos)) = vision {
                    ensure!(
                        span.positions.iter().flatten().all(|&p| p < max_pos),
                        "span RoPE coordinate out of range"
                    );
                    let mut end = 0;
                    for slice in span.embeddings {
                        ensure!(
                            slice.row_offset >= end
                                && slice.rows > 0
                                && slice
                                    .row_offset
                                    .checked_add(slice.rows)
                                    .is_some_and(|n| n <= len)
                                && slice.image_token_offset.checked_add(slice.rows).is_some()
                                && slice.rows.checked_mul(hidden) == Some(slice.values.len())
                                && slice.values.iter().all(|x| x.is_finite()),
                            "invalid visual embedding slice"
                        );
                        end = slice.row_offset + slice.rows;
                    }
                } else {
                    let rope = seq.rope_position();
                    ensure!(
                        span.embeddings.is_empty()
                            && span
                                .positions
                                .iter()
                                .enumerate()
                                .all(|(i, p)| *p == [rope + i; 3]),
                        "span positions do not match the text sequence"
                    );
                }
                let end = total + len;
                placed.push(PlacedSpan {
                    span,
                    rows: total..end,
                    slot,
                });
                total = end;
            }
            ensure!(
                total <= config.max_rows,
                "step exceeds the ubatch-size token limit"
            );
            Ok(StepLayout {
                spans: placed,
                rows: total,
            })
        };
        validate().map_err(StepError::Rejected)
    }

    pub fn state(&self, placed: &PlacedSpan<'_, '_>) -> &S {
        &self.slots[placed.slot]
    }
}

pub(in crate::model) trait BatchBackend {
    fn vision_geometry(&self) -> Option<(usize, usize)> {
        None
    }
    fn image_features(
        &mut self,
        _image: &PreparedImage,
        _cancel: &AtomicBool,
    ) -> Result<Arc<[f32]>> {
        anyhow::bail!("batch model does not support images")
    }
    type State: BatchState;
    type Checkpoints: Checkpoints<Self::State>;
    fn pool(&self) -> &SeqPool<Self::State, Self::Checkpoints>;
    fn pool_mut(&mut self) -> &mut SeqPool<Self::State, Self::Checkpoints>;
    fn model_info(&self) -> &ModelInfo;
    fn chunk(&self) -> usize;
    fn forward(&mut self, layout: &StepLayout<'_, '_>) -> Result<()>;
    fn step_logits(&self) -> &[f32];
    fn model_stats(&self) -> Value;
}

impl<M: BatchBackend> BatchModel for M {
    fn info(&self) -> &ModelInfo {
        self.model_info()
    }
    fn encode_image(&mut self, image: &PreparedImage, cancel: &AtomicBool) -> Result<Arc<[f32]>> {
        self.image_features(image, cancel)
    }
    fn capabilities(&self) -> BatchCapabilities {
        let pool = self.pool();
        let config = pool.config.expect("batch model");
        BatchCapabilities {
            max_slots: config.slots,
            max_rows: config.max_rows,
            max_span_rows: self.chunk(),
            page_size: pool.tile,
            kv_pool_tokens: config.kv_pool_tokens,
            vision: self.vision_geometry().is_some(),
        }
    }
    fn kv_free_blocks(&self) -> usize {
        self.pool().blocks.free_blocks()
    }
    fn prepare_admission(&self, input: &PreparedInput, enabled: bool) -> AdmissionInput {
        AdmissionInput::new(
            input,
            self.pool().tile,
            enabled && self.pool().checkpoints.allows_kv_caching(),
        )
    }
    fn preview_admit(&self, input: &AdmissionInput) -> AdmitPreview {
        let pool = self.pool();
        pool.blocks
            .admission(&pool.probe(input), input.tokens.div_ceil(pool.tile))
    }
    fn admit(&mut self, input: &AdmissionInput) -> Result<Option<AdmittedSlot>, AdmitError> {
        self.pool_mut().admit(input)
    }
    fn step_blocks_needed(&self, spans: &[(SeqId, usize)]) -> usize {
        self.pool().blocks_needed(spans)
    }
    fn release(&mut self, seq: SeqId) -> Result<()> {
        self.pool_mut().release(seq)
    }
    fn execute_step(&mut self, spans: &[Span<'_>]) -> StepResult<StepOutput<'_>> {
        let vocab = self.model_info().vocab_size;
        let layout = self
            .pool()
            .layout(spans, self.chunk(), vocab, self.vision_geometry())?;
        self.pool_mut().reserve(&layout)?;
        let sequences: Vec<_> = layout.head_rows().map(|p| p.span.seq).collect();
        let result = self.forward(&layout).and_then(|()| {
            let bucket =
                StepOutput::validate(layout.rows, sequences.len(), self.step_logits(), vocab)?;
            for placed in &layout.spans {
                self.pool_mut().commit(placed)?;
            }
            Ok(bucket)
        });
        let bucket = result.map_err(|error| {
            self.pool_mut().poisoned = true;
            StepError::Device(error)
        })?;
        let next_capture_at = layout
            .spans
            .iter()
            .map(|p| (p.span.seq, self.pool().next_capture_at(p.slot)))
            .collect();
        Ok(StepOutput {
            rows: layout.rows,
            bucket,
            sequences,
            logits: self.step_logits(),
            vocab_size: vocab,
            next_capture_at,
        })
    }
    fn stats(&self) -> Value {
        let mut stats = self.model_stats();
        let pool = self.pool();
        let mut prefix = pool.blocks.stats(pool.tile);
        if let Some(ssm) = pool.checkpoints.stats() {
            prefix["ssm_pool"] = ssm;
        }
        stats["kv_cpu_metadata_bytes_estimate"] = json!(
            stats["kv_cpu_metadata_bytes_estimate"]
                .as_u64()
                .unwrap_or_default()
                + pool.blocks.sealed_metadata_bytes
        );
        stats["batch_prefix"] = prefix;
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(rows: &[RowIdentity], enabled: bool) -> AdmissionInput {
        AdmissionInput::from_rows(rows.len(), 2, enabled, |i| rows[i].clone())
    }

    #[derive(Default)]
    struct TestState {
        position: usize,
        reservations: [usize; 2],
        fail_second_layer: bool,
        fail_reset: bool,
        fail_attach: bool,
        seal_no_memory: bool,
    }
    impl BatchState for TestState {
        fn position(&self) -> usize {
            self.position
        }
        fn rope_position(&self) -> usize {
            self.position
        }
        fn set_position(&mut self, p: usize) {
            self.position = p;
        }
        fn advance(&mut self, span: &Span<'_>) {
            self.position += span.tokens.len();
        }
        fn reset(&mut self) -> Result<()> {
            ensure!(!self.fail_reset, "test reset error");
            *self = Self::default();
            Ok(())
        }
        fn visit_kv(&self, _: impl FnMut(&Attention) -> Result<()>) -> Result<()> {
            if self.seal_no_memory {
                return Err(crate::npu::PageSealNoMemory.into());
            }
            ensure!(!self.fail_attach, "injected attach failure");
            Ok(())
        }
        fn reserve(&mut self, end: usize) -> Result<()> {
            self.reservations[0] = end;
            ensure!(!self.fail_second_layer, "test layer reservation failure");
            self.reservations[1] = end;
            Ok(())
        }
        fn trim_reservation(&mut self) -> Result<()> {
            self.reservations = [self.position; 2];
            Ok(())
        }
    }

    struct TestModel {
        pool: SeqPool<TestState>,
        info: ModelInfo,
        logits: Vec<f32>,
    }

    impl TestModel {
        fn new() -> Self {
            let cfg = BatchConfig {
                slots: 2,
                max_rows: 4,
                kv_pool_tokens: 12,
                ssm_checkpoints: 0,
            };
            Self {
                pool: SeqPool::new(
                    vec![TestState::default(), TestState::default()],
                    8,
                    2,
                    Some(cfg),
                ),
                info: ModelInfo {
                    id: "test".into(),
                    architecture: "test".into(),
                    context: 8,
                    vocab_size: 2,
                    eos_tokens: vec![0],
                },
                logits: vec![],
            }
        }
        fn admit_one(&mut self) -> SeqId {
            self.admit(&AdmissionInput {
                tokens: 1,
                page_size: 2,
                hashes: None,
            })
            .unwrap()
            .unwrap()
            .seq
        }
    }
    impl BatchBackend for TestModel {
        type State = TestState;
        type Checkpoints = ();
        fn pool(&self) -> &SeqPool<TestState> {
            &self.pool
        }
        fn pool_mut(&mut self) -> &mut SeqPool<TestState> {
            &mut self.pool
        }
        fn model_info(&self) -> &ModelInfo {
            &self.info
        }
        fn chunk(&self) -> usize {
            4
        }
        fn forward(&mut self, _: &StepLayout<'_, '_>) -> Result<()> {
            Ok(())
        }
        fn step_logits(&self) -> &[f32] {
            &self.logits
        }
        fn model_stats(&self) -> Value {
            Value::Null
        }
    }

    fn span(seq: SeqId) -> Span<'static> {
        Span {
            seq,
            start: 0,
            tokens: &[0, 1],
            positions: &[[0; 3], [1; 3]],
            embeddings: &[],
            logits: true,
        }
    }

    #[test]
    fn whole_step_validation_and_slot_generations() -> Result<()> {
        let mut model = TestModel::new();
        let a = model.admit_one();
        let b = model.admit_one();
        for invalid in [
            span(a),
            Span {
                start: 1,
                ..span(b)
            },
            Span {
                tokens: &[0, 2],
                ..span(b)
            },
            Span {
                positions: &[[1; 3], [2; 3]],
                ..span(b)
            },
        ] {
            assert!(matches!(
                model.execute_step(&[span(a), invalid]),
                Err(StepError::Rejected(_))
            ));
            assert!(
                model
                    .pool
                    .slots
                    .iter()
                    .all(|s| s.position == 0 && s.reservations == [0, 0])
            );
        }
        model.release(a)?;
        let c = model.admit_one();
        assert_eq!(c.slot, a.slot);
        assert_ne!(c.generation, a.generation);
        assert!(matches!(
            model.execute_step(&[span(a)]),
            Err(StepError::Rejected(_))
        ));
        assert!(model.pool.layout(&[span(c)], 4, 2, None).is_ok());
        model.pool.slots[b.slot as usize].fail_reset = true;
        assert!(model.release(b).is_err());
        assert!(matches!(
            model.execute_step(&[span(c)]),
            Err(StepError::Device(_))
        ));
        Ok(())
    }

    #[test]
    fn image_identity_and_offsets_match_admission_across_pages() -> Result<()> {
        let mut model = TestModel::new();
        let mut prompt = PreparedInput::text(vec![1; 6]);
        prompt.positions[2] = [1, 2, 1];
        prompt
            .images
            .push(std::sync::Arc::new(crate::vision::PreparedImage {
                identity: [7; 32],
                data: crate::vision::PreparedImageData::Qwen35 {
                    grid: [1, 4, 4],
                    patches: vec![0.; 16 * 1536].into(),
                },
            }));
        prompt.image_spans.push(crate::input::VisualSpan {
            start: 1,
            image_index: 0,
            feature_offset: 0,
            tokens: 4,
        });
        let input = model.prepare_admission(&prompt, true);
        let seq = model.admit(&input)?.unwrap().seq;
        for (start, len, row_offset, rows, offset) in [(0, 3, 1, 2, 0), (3, 3, 0, 2, 2)] {
            let embeddings = [EmbeddedSlice {
                row_offset,
                rows,
                image_id: [7; 32],
                image_token_offset: offset,
                values: &[1., 2.],
            }];
            let spans = [Span {
                seq,
                start,
                tokens: &prompt.tokens[start..start + len],
                positions: &prompt.positions[start..start + len],
                embeddings: &embeddings,
                logits: false,
            }];
            let layout = model.pool.layout(&spans, 4, 2, Some((1, 32))).unwrap();
            model.pool.reserve(&layout).unwrap();
            model.pool.commit(&layout.spans[0])?;
        }
        assert_eq!(
            model.pool.ledger[0].cache.as_ref().unwrap().hashes,
            *input.hashes.as_ref().unwrap()
        );
        model.release(seq)?;
        assert_eq!(model.admit(&input)?.unwrap().cached_tokens, 4);
        Ok(())
    }
    #[test]
    fn seal_oom_preserves_logits_positions_and_other_publications() -> Result<()> {
        let mut model = TestModel::new();
        let request = |token| model.prepare_admission(&PreparedInput::text(vec![token; 4]), true);
        let (a_input, b_input) = (request(0), request(1));
        let a = model.admit(&a_input)?.unwrap().seq;
        let b = model.admit(&b_input)?.unwrap().seq;
        model.pool.slots[a.slot as usize].seal_no_memory = true;
        model.logits = vec![1., 2., 3., 4.];

        for start in [0, 2] {
            let pos = [[start; 3], [start + 1; 3]];
            let spans = [
                Span {
                    start,
                    tokens: &[0, 0],
                    positions: &pos,
                    ..span(a)
                },
                Span {
                    start,
                    tokens: &[1, 1],
                    positions: &pos,
                    ..span(b)
                },
            ];
            let out = model.execute_step(&spans).unwrap();
            assert_eq!(
                out.logits_rows().collect::<Vec<_>>(),
                [(a, &[1., 2.][..]), (b, &[3., 4.][..])]
            );
            assert!(model.pool.slots.iter().all(|s| s.position == start + 2));
            assert!(model.pool.ledger[a.slot as usize].cache.is_none());
            assert!(model.pool.ledger[b.slot as usize].cache.is_some());
        }
        model.release(a)?;
        model.release(b)?;
        assert_eq!(model.preview_admit(&a_input).hit_pages, 0);
        assert_eq!(model.preview_admit(&b_input).hit_pages, 1);
        assert_eq!(model.pool.blocks.stats(2)["blocks_sealed"], 2);
        let next = model.admit(&b_input)?.unwrap();
        assert_eq!(next.cached_tokens, 2);
        model.release(next.seq)
    }

    #[test]
    fn only_valid_logits_commit_in_span_order() {
        for bad in [vec![], vec![0., f32::NAN]] {
            let mut model = TestModel::new();
            let a = model.admit_one();
            let b = model.admit_one();
            let spans = [span(b), span(a)];
            let layout = model.pool.layout(&spans, 4, 2, None).unwrap();
            assert_eq!(layout.spans[0].rows, 0..2);
            assert_eq!(layout.spans[1].rows, 2..4);
            model.logits = vec![1., 2., 3., 4.];
            let out = model.execute_step(&spans).unwrap();
            assert_eq!(
                out.logits_rows().collect::<Vec<_>>(),
                [(b, &[1., 2.][..]), (a, &[3., 4.][..])]
            );
            let spans = [
                Span {
                    start: 2,
                    positions: &[[2; 3], [3; 3]],
                    logits: false,
                    ..span(b)
                },
                Span {
                    start: 2,
                    positions: &[[2; 3], [3; 3]],
                    ..span(a)
                },
            ];
            model.logits = vec![5., 6.];
            let out = model.execute_step(&spans).unwrap();
            assert_eq!(out.logits_rows().collect::<Vec<_>>(), [(a, &[5., 6.][..])]);
            model.logits = bad;
            let spans = [Span {
                start: 4,
                positions: &[[4; 3], [5; 3]],
                ..span(a)
            }];
            assert!(matches!(
                model.execute_step(&spans),
                Err(StepError::Device(_))
            ));
            assert!(model.pool.slots.iter().all(|s| s.position == 4));
            assert!(matches!(
                model.execute_step(&spans),
                Err(StepError::Device(_))
            ));
        }
    }

    impl crate::model::batch::ssm_pool::SsmState for TestState {
        type Checkpoint = usize;
        fn checkpoint_bytes(&self) -> usize {
            size_of::<usize>()
        }
        fn new_checkpoint(&self) -> Result<usize> {
            Ok(self.position)
        }
        fn copy_into_checkpoint(&self, dst: &mut usize) -> Result<()> {
            *dst = self.position;
            Ok(())
        }
        fn copy_from_checkpoint(&mut self, src: &usize) -> Result<()> {
            self.position = *src;
            Ok(())
        }
        fn swap_checkpoint(&mut self, buf: &mut usize) -> Result<()> {
            std::mem::swap(&mut self.position, buf);
            Ok(())
        }
    }

    #[test]
    fn disabled_ssm_pool_skips_hashes_and_sealing() -> Result<()> {
        use crate::model::batch::ssm_pool::SsmCheckpointPool;
        let cfg = BatchConfig {
            slots: 2,
            max_rows: 4,
            kv_pool_tokens: 4,
            ssm_checkpoints: 0,
        };
        let states = vec![TestState::default(), TestState::default()];
        let checkpoints = SsmCheckpointPool::new(&states[0], cfg.ssm_checkpoints)?;
        let mut pool = SeqPool::with_checkpoints(states, 4, 2, Some(cfg), checkpoints);
        let rows = (0..2)
            .map(|i| RowIdentity {
                token: 0,
                position: [i; 3],
                image: None,
            })
            .collect::<Vec<_>>();
        let prepared = input(&rows, pool.checkpoints.allows_kv_caching());
        assert!(prepared.hashes.is_none());
        let seq = pool.admit(&prepared)?.unwrap().seq;
        assert!(pool.ledger[seq.slot as usize].cache.is_none());
        let spans = [Span {
            seq,
            start: 0,
            tokens: &[0, 0],
            positions: &[[0; 3], [1; 3]],
            embeddings: &[],
            logits: true,
        }];
        let layout = pool.layout(&spans, 4, 1, None).unwrap();
        pool.reserve(&layout).unwrap();
        pool.commit(&layout.spans[0])?;
        pool.release(seq)?;
        assert_eq!(pool.blocks.stats(2)["blocks_sealed"], 0);
        assert_eq!(pool.blocks.stats(2)["cached_blocks"], 0);
        assert_eq!(pool.checkpoints.stats().unwrap()["allocated_slots"], 0);
        Ok(())
    }

    #[test]
    fn exact_page_prompts_publish_after_logits_and_admit_against_real_free_count() -> Result<()> {
        let cfg = BatchConfig {
            slots: 3,
            max_rows: 8,
            kv_pool_tokens: 6,
            ssm_checkpoints: 0,
        };
        let mut pool = SeqPool::new(
            (0..3).map(|_| TestState::default()).collect(),
            8,
            2,
            Some(cfg),
        );
        let rows: Vec<_> = (0..3)
            .map(|i| RowIdentity {
                token: i as u32,
                position: [i; 3],
                image: None,
            })
            .collect();
        let original = pool.admit(&input(&rows[..2], true))?.unwrap();
        let spans = [Span {
            seq: original.seq,
            start: 0,
            tokens: &[0, 1],
            positions: &[[0; 3], [1; 3]],
            embeddings: &[],
            logits: true,
        }];
        let layout = pool.layout(&spans, 8, 8, None).unwrap();
        assert_eq!(layout.head_rows().count(), 1);
        pool.reserve(&layout).unwrap();
        pool.commit(&layout.spans[0])?;
        pool.release(original.seq)?;

        assert!(pool.probe(&input(&rows[..2], true)).is_empty());
        let hits = pool.probe(&input(&rows, true));
        assert_eq!(hits.len(), 1);
        assert_eq!(pool.blocks.admission(&hits, 2).immediate_blocks, 2);
        pool.slots[0].fail_attach = true;
        assert!(matches!(
            pool.admit(&input(&rows, true)),
            Err(AdmitError::Request(_))
        ));
        assert!(!pool.poisoned);
        assert!(pool.ledger[0].blocks.is_empty());
        assert_eq!(pool.blocks.free_blocks(), 3);
        let a = pool.admit(&input(&rows, true))?.unwrap();
        assert_eq!(a.cached_tokens, 2);
        assert_eq!(pool.blocks.free_blocks(), 1);
        assert_eq!(pool.blocks.admission(&hits, 2).immediate_blocks, 1);
        let b = pool.admit(&input(&rows, true))?.unwrap();
        assert_eq!(pool.blocks.free_blocks(), 0);
        assert!(pool.admit(&input(&rows, true))?.is_none());
        pool.release(a.seq)?;
        assert_eq!(pool.blocks.free_blocks(), 1);
        pool.release(b.seq)?;
        assert_eq!(pool.blocks.stats(2)["cached_blocks"], 1);
        assert_eq!(pool.blocks.free_blocks(), 3);
        pool.slots[0].fail_attach = true;
        pool.slots[0].fail_reset = true;
        assert!(matches!(
            pool.admit(&input(&rows, true)),
            Err(AdmitError::Worker(_))
        ));
        assert!(pool.poisoned);
        Ok(())
    }

    #[test]
    fn indexes_the_executed_suffix_when_it_differs_from_admission() -> Result<()> {
        let cfg = BatchConfig {
            slots: 2,
            max_rows: 4,
            kv_pool_tokens: 8,
            ssm_checkpoints: 0,
        };
        let mut pool = SeqPool::new(
            vec![TestState::default(), TestState::default()],
            8,
            2,
            Some(cfg),
        );
        let mut rows: Vec<_> = (0..5)
            .map(|i| RowIdentity {
                token: i as u32,
                position: [i; 3],
                image: None,
            })
            .collect();
        let seq = pool.admit(&input(&rows, true))?.unwrap().seq;
        let spans = [Span {
            seq,
            start: 0,
            tokens: &[0, 1, 6, 3],
            positions: &[[0; 3], [1; 3], [2; 3], [3; 3]],
            embeddings: &[],
            logits: true,
        }];
        let layout = pool.layout(&spans, 4, 8, None).unwrap();
        pool.reserve(&layout).unwrap();
        pool.commit(&layout.spans[0])?;
        pool.release(seq)?;
        assert_eq!(pool.probe(&input(&rows, true)).len(), 1);
        rows[2].token = 6;
        assert_eq!(pool.probe(&input(&rows, true)).len(), 2);
        Ok(())
    }

    #[test]
    fn reservation_error_rolls_back_entire_step() -> Result<()> {
        let cfg = BatchConfig {
            slots: 2,
            max_rows: 8,
            kv_pool_tokens: 16,
            ssm_checkpoints: 0,
        };
        let mut pool = SeqPool::new(
            vec![TestState::default(), TestState::default()],
            16,
            2,
            Some(cfg),
        );
        let row = RowIdentity {
            token: 1,
            position: [0; 3],
            image: None,
        };
        let a = pool
            .admit(&input(std::slice::from_ref(&row), false))?
            .unwrap()
            .seq;
        let b = pool.admit(&input(&[row], false))?.unwrap().seq;
        let span = |seq| Span {
            seq,
            start: 0,
            tokens: &[1, 2, 3],
            positions: &[[0; 3], [1; 3], [2; 3]],
            logits: false,
            embeddings: &[],
        };
        let spans = [span(a), span(b)];
        pool.slots[1].fail_second_layer = true;
        let free = pool.blocks.free_blocks();
        let layout = pool.layout(&spans, 4, 4, None).unwrap();
        assert!(matches!(pool.reserve(&layout), Err(StepError::Reservation(seq,_)) if seq==b));
        assert_eq!(pool.blocks.free_blocks(), free);
        assert!(pool.ledger.iter().all(|slot| slot.blocks.len() == 1));
        assert!(
            pool.slots
                .iter()
                .all(|s| s.reservations == [0, 0] && s.position == 0)
        );
        pool.release(b)?;
        let layout = pool.layout(&spans[..1], 4, 4, None).unwrap();
        pool.reserve(&layout).unwrap();
        pool.commit(&layout.spans[0])?;
        assert_eq!(pool.slots[0].position, 3);
        assert!(matches!(
            pool.layout(&spans[1..], 4, 4, None),
            Err(StepError::Rejected(_))
        ));
        pool.release(a)?;
        assert_eq!(pool.blocks.free_blocks(), 8);
        Ok(())
    }
}
