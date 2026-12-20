use super::runtime::Qwen35;
#[cfg(feature = "vision-encoder")]
use crate::model::vision::Encoder;
use crate::model::{LanguageModel, PreparedPrefill};
#[cfg(feature = "vision-encoder")]
use anyhow::Context;
use anyhow::{Result, ensure};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Copy)]
pub(super) struct EmbeddedChunk<'a> {
    pub positions: &'a [[usize; 3]],
    pub features: &'a [(usize, &'a [f32])],
}

impl Qwen35 {
    #[cfg(feature = "vision-encoder")]
    pub(super) fn encode_prepared_image(
        &mut self,
        image: &crate::vision::PreparedImage,
        cancel: &AtomicBool,
    ) -> Result<std::sync::Arc<[f32]>> {
        let root = self
            .vision_config
            .as_ref()
            .context("this checkpoint does not contain a supported image encoder")?;
        if self.vision.is_none() {
            let domain = 14u32
                .checked_sub(self.backends.len() as u32)
                .context("no free IOMMU domain for vision")?;
            ensure!(
                !self
                    .backends
                    .iter()
                    .chain(self.weights.head.backend())
                    .any(|b| b.domain_id() == domain)
                    && (self.weights.paging.is_none()
                        || domain != crate::model::experts::paged::COLD_DOMAIN)
                    && self
                        .dflash
                        .as_ref()
                        .is_none_or(|draft| !draft.uses_domain(domain))
                    && self
                        .mtp
                        .as_ref()
                        .is_none_or(|draft| draft.backend.domain_id() != domain),
                "vision IOMMU domain {domain} is already in use"
            );
            self.vision = Some(Encoder::load_cancellable(
                root,
                &self.options,
                &self.loader.store,
                domain,
                Some(cancel),
            )?);
        }
        let feature =
            self.vision
                .as_mut()
                .unwrap()
                .encode(image, &self.weights.cpu.pool, cancel)?;
        ensure!(
            feature.len() == image.tokens() * self.weights.config.hidden_size,
            "vision/text hidden size mismatch"
        );
        Ok(feature)
    }

    #[cfg(not(feature = "vision-encoder"))]
    pub(super) fn encode_prepared_image(
        &mut self,
        _image: &crate::vision::PreparedImage,
        _cancel: &AtomicBool,
    ) -> Result<std::sync::Arc<[f32]>> {
        anyhow::bail!("vision encoder support is disabled in this build")
    }

    pub(super) fn consume_prepared(
        &mut self,
        prepared: PreparedPrefill<'_>,
        cancel: &AtomicBool,
        mut progress: Option<&mut dyn FnMut(crate::progress::ModelProgress)>,
    ) -> Result<()> {
        let PreparedPrefill {
            input,
            start,
            steps,
            checkpoint,
            plan_id,
        } = prepared;
        input.validate()?;
        ensure!(
            input.next_position <= self.weights.config.max_position_embeddings,
            "prompt RoPE coordinate out of range"
        );
        ensure!(
            self.round.is_none(),
            "Qwen3.5 verification transaction is active"
        );
        ensure!(
            start == self.sequences.single().position
                && start < input.tokens.len()
                && input.positions.len() == input.tokens.len(),
            "prepared input position mismatch"
        );
        self.check_input(&input.tokens[start..])?;
        ensure!(
            checkpoint == self.prefix_cache.last_position()
                && steps.first().is_some_and(|s| s.range.start == start)
                && steps
                    .last()
                    .is_some_and(|s| s.range.end == input.tokens.len()),
            "prepared prefill no longer matches the prefix cache"
        );
        self.workspaces
            .begin_prepared(start..input.tokens.len(), plan_id)?;
        let result = (|| {
            self.reserve(input.tokens.len())?;
            let spans = || input.image_spans.iter().filter(|s| s.end() > start);
            let mut needed = vec![false; input.images.len()];
            for span in spans() {
                needed[span.image_index] = true;
            }
            let total = needed.iter().filter(|&&need| need).count();
            let mut encoded = vec![None; input.images.len()];
            for (completed, i) in needed
                .into_iter()
                .enumerate()
                .filter_map(|(i, need)| need.then_some(i))
                .enumerate()
            {
                if let Some(progress) = progress.as_mut() {
                    progress(crate::progress::ModelProgress::Vision { completed, total });
                }
                ensure!(!cancel.load(Ordering::Relaxed), "generation cancelled");
                encoded[i] = Some(self.encode_prepared_image(&input.images[i], cancel)?);
            }
            let hidden = self.weights.config.hidden_size;
            let features: Vec<_> = spans()
                .map(|span| {
                    let start = span.feature_offset * hidden;
                    let end = start + span.tokens * hidden;
                    (
                        span.start,
                        &encoded[span.image_index].as_ref().unwrap()[start..end],
                    )
                })
                .collect();
            let mut rows = 0;
            if let Some(progress) = progress.as_mut() {
                progress(crate::progress::ModelProgress::Prefill {
                    completed: 0,
                    total: input.tokens.len() - start,
                });
            }
            self.prefix_cache.begin_request();
            for group in crate::model::prefill::groups(
                &steps,
                self.options.chunk,
                self.options.prefill_ubatches,
            ) {
                if group[0].checkpoint {
                    self.save_prefix_checkpoint()?;
                }
                let mut inputs = [(&[][..], None); 2];
                for (input_batch, step) in inputs.iter_mut().zip(group) {
                    *input_batch = (
                        &input.tokens[step.range.clone()],
                        Some(EmbeddedChunk {
                            positions: &input.positions[step.range.clone()],
                            features: &features,
                        }),
                    );
                }
                crate::progress::prefill_shape(group[0].range.len() != self.options.chunk, || {
                    if self.weights.paging.is_some() {
                        self.prompt_chunk(inputs[0].0, Some(cancel), inputs[0].1)
                    } else {
                        self.execute(&inputs[..group.len()], Some(cancel), false)
                    }
                })?;
                rows = (group.last().unwrap().range.len() - 1) % self.options.chunk + 1;
                let completed = group.last().unwrap().range.end - start;
                let total = input.tokens.len() - start;
                if completed < total
                    && let Some(progress) = progress.as_mut()
                {
                    progress(crate::progress::ModelProgress::Prefill { completed, total });
                }
            }
            ensure!(!cancel.load(Ordering::Relaxed), "generation cancelled");
            let total = input.tokens.len() - start;
            if total > crate::model::experts::DECODE_BATCH_MAX_ROWS
                && let Some(paging) = &self.weights.paging
            {
                paging.on_prefill(total);
            }
            self.sequences.single_mut().next_rope_position = input.next_position;
            self.output_head(rows)?;
            if let Some(progress) = progress.as_mut() {
                let total = input.tokens.len() - start;
                progress(crate::progress::ModelProgress::Prefill {
                    completed: total,
                    total,
                });
            }
            Ok(())
        })();
        self.complete_input(result)
    }
}
