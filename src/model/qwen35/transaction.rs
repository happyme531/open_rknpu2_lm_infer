//! Atomic hybrid target verification. GDN retains compact inputs; attention
//! appends tentative KV and discards the unaccepted suffix at commit/abort.
use super::{decoder::LayerSeqState, runtime::Qwen35};
use crate::{model::LanguageModel, ops::norm};
use anyhow::{Context, Result, ensure};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

pub(super) struct Round {
    pub tokens: Vec<u32>,
    pub hidden: Vec<f32>,
}

#[cfg(test)]
#[path = "transaction_tests.rs"]
mod tests;

impl Qwen35 {
    /// Return one next-token logit row per real input, without committing state.
    /// Rows are [pending anchor, proposals...], with no NPU padding in this ABI.
    pub fn verify_tokens(&mut self, tokens: &[u32], cancel: &AtomicBool) -> Result<&[f32]> {
        let verify_start = Instant::now();
        ensure!(
            self.round.is_none(),
            "Qwen3.5 verification transaction is active"
        );
        self.check_input(tokens)?;
        ensure!(
            tokens.len() <= 8.max(self.options.speculation.window() + 1)
                && tokens.len() <= self.options.chunk,
            "verification exceeds the reserved speculative window or ubatch"
        );
        self.reserve(self.sequences.single().position + tokens.len())?;
        self.release_prefill_workspaces()?;
        self.round = Some(Round {
            tokens: tokens.to_vec(),
            hidden: Vec::new(),
        });
        let result = (|| -> Result<()> {
            self.chunk_mode(tokens, Some(cancel), None, true)?;
            ensure!(!cancel.load(Ordering::Relaxed), "generation cancelled");
            let head_start = Instant::now();
            let rows = tokens.len();
            let h = self.weights.config.hidden_size;
            self.phases
                .context(self.sequences.single().position, rows, -1, true);
            self.phases
                .trace("target head preparation", || -> Result<()> {
                    norm::rms_norm(
                        &self.work.hidden[..rows * h],
                        &self.weights.final_norm,
                        self.weights.config.epsilon,
                        self.weights.config.zero_centered_norm,
                        &mut self.work.normalized[..rows * h],
                    )?;
                    self.round
                        .as_mut()
                        .unwrap()
                        .hidden
                        .extend_from_slice(&self.work.normalized[..rows * h]);
                    self.logits.resize(rows * self.info.vocab_size, 0.);
                    self.weights.head.prepare(rows)
                })?;
            self.phases.trace("target head", || {
                self.weights.head.run(
                    &self.weights.cpu,
                    &self.work.normalized[..rows * h],
                    &mut self.logits,
                    rows,
                )
            })?;
            self.head_ms += head_start.elapsed().as_secs_f64() * 1000.;
            ensure!(
                self.phases.trace("target logits finite check", || self
                    .logits
                    .iter()
                    .all(|v| v.is_finite())),
                "nonfinite verification logits"
            );
            Ok(())
        })();
        if let Err(error) = result {
            self.abort_verification()?;
            return Err(error);
        }
        self.phases.span("target verify", verify_start);
        Ok(&self.logits)
    }

    /// Commit anchor plus the accepted proposal prefix. On device failure all
    /// model state is invalidated, so a partially committed cache cannot escape.
    pub fn finish_verification(&mut self, consumed: usize) -> Result<()> {
        let round = self
            .round
            .as_ref()
            .context("no active target verification")?;
        ensure!(
            (1..=round.tokens.len()).contains(&consumed),
            "invalid target commit boundary"
        );
        let result = (|| -> Result<()> {
            let position = self.sequences.single().position + consumed;
            for mixer in self.sequences.single_mut().mixers.iter_mut() {
                match mixer {
                    LayerSeqState::Recurrent(state) => {
                        state.finish_round(&self.weights.cpu.pool, consumed)?
                    }
                    LayerSeqState::Attention(cache) => cache.truncate(position)?,
                }
            }
            if let Some(mtp) = &mut self.mtp {
                let round = self.round.as_ref().unwrap();
                let h = self.weights.config.hidden_size;
                let mut embeddings = vec![0.; consumed * h];
                for (r, &token) in round.tokens[..consumed].iter().enumerate() {
                    self.weights
                        .embedding
                        .row(token as usize, &mut embeddings[r * h..(r + 1) * h]);
                }
                let rope: Vec<_> = (self.sequences.single().next_rope_position
                    ..self.sequences.single().next_rope_position + consumed)
                    .map(|p| [p; 3])
                    .collect();
                mtp.catch_up(
                    &self.weights.config,
                    &self.weights.cpu,
                    &embeddings,
                    &round.hidden[..consumed * h],
                    &rope,
                    &self.weights.trace,
                )?;
            }
            self.sequences.single_mut().position += consumed;
            self.sequences.single_mut().next_rope_position += consumed;
            self.features.commit(consumed);
            self.flush_features(None)?;
            let vocab = self.info.vocab_size;
            self.logits
                .copy_within((consumed - 1) * vocab..consumed * vocab, 0);
            self.logits.truncate(vocab);
            self.round = None;
            Ok(())
        })();
        if result.is_err() {
            self.reset()?;
        }
        result
    }

    pub fn abort_verification(&mut self) -> Result<()> {
        let verified = self.round.take().is_some();
        self.features.abort();
        if let Some(paging) = &self.weights.paging {
            paging.clear_step_telemetry();
        }
        let result = (|| -> Result<()> {
            if let Some(mtp) = &mut self.mtp {
                mtp.abort()?;
            }
            if let Some(draft) = &self.dflash {
                draft.abort()?;
            }
            if !verified {
                return Ok(());
            }
            let position = self.sequences.single().position;
            for mixer in self.sequences.single_mut().mixers.iter_mut() {
                match mixer {
                    LayerSeqState::Recurrent(state) => state.abort_round(),
                    LayerSeqState::Attention(cache) => cache.truncate(position)?,
                }
            }
            // The last committed logits may have been overwritten by verify.
            self.logits.clear();
            Ok(())
        })();
        if result.is_err() {
            self.reset()?;
        }
        result
    }
}
