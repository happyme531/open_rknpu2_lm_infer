use super::{
    decoder::{Execution, LayerSeqState, MixerSpan},
    runtime::{Qwen35, SeqState},
    timings::Phase,
};
use crate::model::batch::ssm_pool::SsmCheckpointPool;
use crate::{
    model::{
        ModelInfo,
        batch::{
            self, Span, StepLayout,
            runtime::{BatchBackend, BatchState, SeqPool},
        },
    },
    npu::Attention,
    ops::norm,
};
use anyhow::Result;
use serde_json::Value;
use std::time::Instant;

impl BatchState for SeqState {
    fn position(&self) -> usize {
        self.position
    }

    fn rope_position(&self) -> usize {
        self.next_rope_position
    }

    fn set_position(&mut self, position: usize) {
        self.position = position;
        self.next_rope_position = position;
    }

    fn advance(&mut self, span: &Span<'_>) {
        self.advance(span.positions);
    }

    fn reset(&mut self) -> Result<()> {
        self.reset()
    }

    fn visit_kv(&self, mut visit: impl FnMut(&Attention) -> Result<()>) -> Result<()> {
        for layer in self.mixers.iter() {
            if let LayerSeqState::Attention(cache) = &*layer {
                visit(cache)?;
            }
        }
        Ok(())
    }
}

impl BatchBackend for Qwen35 {
    fn vision_geometry(&self) -> Option<(usize, usize)> {
        let c = &self.weights.config;
        self.vision_config
            .is_some()
            .then_some((c.hidden_size, c.max_position_embeddings))
    }
    fn image_features(
        &mut self,
        image: &crate::vision::PreparedImage,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<std::sync::Arc<[f32]>> {
        self.encode_prepared_image(image, cancel)
    }
    type State = SeqState;
    type Checkpoints = SsmCheckpointPool<SeqState>;

    fn model_info(&self) -> &ModelInfo {
        &self.info
    }
    fn chunk(&self) -> usize {
        self.options.chunk
    }
    fn pool(&self) -> &SeqPool<SeqState, SsmCheckpointPool<SeqState>> {
        &self.sequences
    }
    fn pool_mut(&mut self) -> &mut SeqPool<SeqState, SsmCheckpointPool<SeqState>> {
        &mut self.sequences
    }
    fn forward(&mut self, layout: &StepLayout<'_, '_>) -> Result<()> {
        self.step(layout)
    }
    fn step_logits(&self) -> &[f32] {
        &self.logits
    }

    fn model_stats(&self) -> Value {
        let mut stats = batch::memory_stats(
            crate::model::metrics::backend_stats(&self.backends, self.weights.head.backend()),
            self.sequences.states().map(|seq| {
                let mut caches = Vec::new();
                let mut bytes = 0;
                for layer in seq.mixers.iter() {
                    match &*layer {
                        LayerSeqState::Attention(cache) => caches.push(cache.batch_memory()),
                        LayerSeqState::Recurrent(state) => {
                            let mem = state.memory_usage();
                            bytes += mem.canonical_state_bytes
                                + mem.convolution_history_bytes
                                + mem.verification_state_bytes
                                + mem.update_log_bytes;
                        }
                    }
                }
                (caches, bytes)
            }),
            self.sequences.reset_stats(),
            &self.backends,
        );
        #[cfg(feature = "vision-encoder")]
        let vision = serde_json::json!({
            "enabled": self.vision_config.is_some(),
            "iommu_live_bytes": self.vision.as_ref().map(|v| v.device().domain_live_bytes()),
            "encoder_calls": self.vision.as_ref().map_or(0, |v| v.calls),
            "cache_hits": self.vision.as_ref().map_or(0, |v| v.hits),
        });
        #[cfg(not(feature = "vision-encoder"))]
        let vision = serde_json::json!({
            "enabled": false, "iommu_live_bytes": null, "encoder_calls": 0, "cache_hits": 0,
        });
        stats["vision"] = vision;
        stats["gdn_workspace"] = self.work.recurrent.backend_stats();
        stats["cpu_scratch_bytes"] =
            serde_json::json!(self.work.allocated_bytes() + self.logits.capacity() * 4);
        stats
    }
}

impl Qwen35 {
    #[cfg(all(test, feature = "model-qwen35"))]
    pub(crate) fn use_cpu_gdn_for_test(&mut self) {
        self.work.recurrent = crate::layers::gated_delta::Scratch::default();
    }

    fn step(&mut self, layout: &StepLayout<'_, '_>) -> Result<()> {
        let weights = &mut self.weights;
        let work = &mut self.work;
        let h = weights.config.hidden_size;
        self.phases.measure(Phase::Cpu, || {
            let tokens = layout.spans.iter().flat_map(|placed| placed.span.tokens);
            for (&token, row) in tokens.zip(work.hidden[..layout.rows * h].chunks_exact_mut(h)) {
                weights.embedding.row(token as usize, row);
            }
            for placed in &layout.spans {
                for slice in placed.span.embeddings {
                    let start = (placed.rows.start + slice.row_offset) * h;
                    work.hidden[start..start + slice.values.len()].copy_from_slice(slice.values);
                }
            }
        });
        for (index, layer) in weights.layers.iter_mut().enumerate() {
            let e = Execution {
                config: &weights.config,
                cpu: &weights.cpu,
                rows: layout.rows,
                position: layout.spans[0].span.start,
                index: index as i32,
                trace: &weights.trace,
                rope_positions: &[],
                verify: false,
            };
            let inputs = layout.spans.iter().map(|placed| MixerSpan {
                state: self.sequences.state(placed).mixers.lock(index),
                rows: placed.rows.clone(),
                position: placed.span.start,
                rope: placed.span.positions,
            });
            layer.forward_spans(work, &e, &mut self.phases, weights.paging.as_ref(), inputs)?;
        }
        if self.options.compress_w8a8 {
            crate::npu::release_compression_scratch(&self.backends);
        }
        let start = Instant::now();
        for (index, placed) in layout.head_rows().enumerate() {
            let row = placed.rows.end - 1;
            let out = index * h;
            norm::rms_norm(
                &work.hidden[row * h..(row + 1) * h],
                &weights.final_norm,
                weights.config.epsilon,
                weights.config.zero_centered_norm,
                &mut work.normalized[out..out + h],
            )?;
        }
        let head_rows = layout.head_rows().count();
        self.logits.resize(head_rows * self.info.vocab_size, 0.);
        if head_rows != 0 {
            weights.head.run(
                &weights.cpu,
                &work.normalized[..head_rows * h],
                &mut self.logits,
                head_rows,
            )?;
        }
        self.head_ms += start.elapsed().as_secs_f64() * 1000.;
        Ok(())
    }
}
