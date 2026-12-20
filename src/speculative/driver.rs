use super::RoundPlan;
use crate::{
    model::LanguageModel,
    sampling::{DraftSampling, Sampler},
};
use anyhow::{Result, ensure};
use std::{sync::atomic::AtomicBool, time::Instant};

#[derive(Clone, Copy, Debug)]
pub struct DraftOptions {
    pub p_min: f64,
    /// Adaptive early-stop cutoff applied only to positions `> min_draft`.
    pub p_min_adapt: f64,
    /// Keep the already computed proposal, then stop continuation below p_min.
    /// Otherwise omit the low-confidence proposal, as llama.cpp does.
    pub keep_low_confidence: bool,
    pub collect_confidence: bool,
    pub sampling: DraftSampling,
    pub confidence_top_k: usize,
    pub max_draft_override: Option<usize>,
    pub p_min_ext: f64,
    pub base_pos: usize,
    pub adaptive_len: Option<super::adaptive::AdaptiveLenOptions>,
}
impl Default for DraftOptions {
    fn default() -> Self {
        Self {
            p_min: 0.,
            p_min_adapt: 0.,
            keep_low_confidence: false,
            collect_confidence: false,
            sampling: DraftSampling::Greedy,
            confidence_top_k: 10,
            max_draft_override: None,
            p_min_ext: 0.,
            base_pos: 0,
            adaptive_len: None,
        }
    }
}

pub struct VerifiedRound {
    pub inputs: Vec<u32>,
    pub output: Vec<u32>,
    pub logits: Vec<f32>,
    pub accepted: usize,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub draft_attempts: usize,
    pub draft_confidence: Vec<f64>,
    pub confidence_stopped: bool,
    pub planned_drafts: usize,
    pub parallel_draft: bool,
    pub truncated_drafts: usize,
    pub adaptive_fallback_invalid: bool,
}

/// Leave a verified transaction open so the caller can apply EOS/stop/length
/// before committing the exact prefix and publishing any streaming events.
pub fn run_round(
    model: &mut dyn LanguageModel,
    sampler: &mut Sampler,
    anchor: u32,
    remaining: usize,
    cancel: &AtomicBool,
) -> Result<VerifiedRound> {
    let options = DraftOptions {
        p_min: model.speculation_p_min(),
        sampling: model.speculation_sampling(),
        ..Default::default()
    };
    run_round_with_options(model, sampler, anchor, remaining, cancel, options)
}

pub fn run_round_with_options(
    model: &mut dyn LanguageModel,
    sampler: &mut Sampler,
    anchor: u32,
    remaining: usize,
    cancel: &AtomicBool,
    options: DraftOptions,
) -> Result<VerifiedRound> {
    ensure!(
        options.p_min.is_finite() && (0. ..=1.).contains(&options.p_min),
        "draft p_min must be in [0,1]"
    );
    ensure!(
        options.p_min_adapt.is_finite() && (0. ..=1.).contains(&options.p_min_adapt),
        "draft p_min_adapt must be in [0,1]"
    );
    ensure!(
        options.p_min_ext.is_finite() && (0. ..=1.).contains(&options.p_min_ext),
        "draft p_min_ext must be in [0,1]"
    );
    let max_draft = options
        .max_draft_override
        .map_or(model.speculation_window(), |w| {
            w.min(model.speculation_window())
        });
    let plan = RoundPlan::new(model.position(), model.info().context, remaining, max_draft)?
        .ok_or_else(|| anyhow::anyhow!("no speculative context/output budget"))?;
    let planned_drafts = plan.draft_tokens();
    let adaptive_len = options.adaptive_len;
    let min_draft = adaptive_len.map_or(0, |a| a.min_draft);
    let can_adaptive_truncate = adaptive_len.is_some_and(|a| planned_drafts > a.min_draft.max(1));
    let result = (|| -> Result<VerifiedRound> {
        let mut proposal_sampler = sampler.draft(options.sampling);
        let mut target_history = sampler.clone();
        let mut distributions = Vec::with_capacity(plan.draft_tokens());
        let mut inputs = vec![anchor];
        let mut draft_confidence = Vec::new();
        let mut draft_attempts = 0;
        let mut confidence_stopped = false;
        let mut cum_surv = 1.0_f64;
        let mut truncated_drafts = 0usize;
        let mut adaptive_fallback_invalid = false;
        let start = Instant::now();
        let mut block = if plan.draft_tokens() > 0 {
            model.draft_block_logits(anchor, plan.draft_tokens(), cancel)?
        } else {
            None
        };
        let parallel_draft = block.is_some();
        let vocab = model.info().vocab_size;
        ensure!(
            block
                .as_ref()
                .is_none_or(|values| values.len() == plan.draft_tokens() * vocab),
            "incorrect parallel draft logits shape"
        );
        for row in 0..plan.draft_tokens() {
            let pos = row + 1;
            // Caller's static `p_min` applies at every position; adaptive
            // thresholds (`p_min_adapt` / `p_min_ext`) only engage beyond `min_draft`.
            let row_cutoff = if adaptive_len.is_some() && pos <= min_draft {
                options.p_min
            } else {
                let mut c = options.p_min.max(options.p_min_adapt);
                if options.p_min_ext > 0. && pos > options.base_pos {
                    c = c.max(options.p_min_ext);
                }
                c
            };
            let adjust_cutoff = if options.keep_low_confidence {
                0.
            } else {
                row_cutoff
            };
            let previous = *inputs.last().unwrap();
            let (logits, learned) = if let Some(values) = &mut block {
                let logits = &mut values[row * vocab..(row + 1) * vocab];
                let learned = model.adjust_draft_logits(row, previous, logits, adjust_cutoff)?;
                (&*logits, learned)
            } else {
                (model.draft_logits(previous, cancel)?, None)
            };
            draft_attempts += 1;
            // The stopping decision is made before sampling, independently of
            // the proposed token. q remains the true processed distribution.
            let need_confidence =
                row_cutoff > 0. || options.collect_confidence || can_adaptive_truncate;
            let (low, row_confidence) = if need_confidence {
                let confidence = if let Some(confidence) = learned {
                    confidence
                } else if options.sampling == DraftSampling::Probabilistic
                    && proposal_sampler.greedy()
                {
                    1.
                } else {
                    proposal_sampler.draft_confidence(logits, options.confidence_top_k)?
                };
                draft_confidence.push(confidence);
                (row_cutoff > 0. && confidence < row_cutoff, Some(confidence))
            } else {
                (false, None)
            };
            if low && !options.keep_low_confidence {
                confidence_stopped = true;
                break;
            }
            let q = proposal_sampler.distribution(logits)?;
            let token = proposal_sampler.draw(&q);
            proposal_sampler.observe(token);
            inputs.push(token);
            distributions.push(q);
            if let Some(confidence) = row_confidence {
                cum_surv *= confidence.clamp(0., 1.);
            }
            if low {
                confidence_stopped = true;
                break;
            }
            if let Some(alen) = adaptive_len
                && pos >= min_draft
                && row + 1 < plan.draft_tokens()
                && alen.p_surv_min > 0.
                && cum_surv < alen.p_surv_min
            {
                confidence_stopped = true;
                break;
            }
        }
        if can_adaptive_truncate
            && let Some(alen) = adaptive_len
            && distributions.len() > alen.min_draft.max(1)
        {
            let dec = super::adaptive::select_optimal_length(
                &draft_confidence[..distributions.len()],
                alen.min_draft,
                alen.row_cost_ratio,
                alen.p_surv_min,
            );
            adaptive_fallback_invalid = dec.fallback_invalid;
            if dec.k_selected < distributions.len() {
                truncated_drafts = distributions.len() - dec.k_selected;
                inputs.truncate(1 + dec.k_selected);
                distributions.truncate(dec.k_selected);
            }
        }
        let draft_ms = start.elapsed().as_secs_f64() * 1000.;
        let start = Instant::now();
        let logits = model.verify_tokens(&inputs, cancel)?.to_vec();
        let verify_ms = start.elapsed().as_secs_f64() * 1000.;
        let vocab = model.info().vocab_size;
        ensure!(
            logits.len() == inputs.len() * vocab,
            "incorrect verification logits shape"
        );
        let mut output = Vec::new();
        let mut accepted = 0;
        for (r, q) in distributions.iter().enumerate() {
            let proposal = inputs[r + 1];
            let (token, matches) = if options.sampling == DraftSampling::Greedy {
                let token =
                    sampler.sample_via(&mut target_history, &logits[r * vocab..(r + 1) * vocab])?;
                (token, token == proposal)
            } else {
                let p = target_history.distribution(&logits[r * vocab..(r + 1) * vocab])?;
                let matches = sampler.accept(&p, q, proposal)?;
                let token = if matches {
                    proposal
                } else {
                    sampler.draw(&p.residual(q)?)
                };
                (token, matches)
            };
            if matches {
                output.push(proposal);
                target_history.observe(proposal);
                accepted += 1;
            } else {
                output.push(token);
                break;
            }
        }
        if accepted == distributions.len() {
            let r = accepted;
            output.push(
                sampler.sample_via(&mut target_history, &logits[r * vocab..(r + 1) * vocab])?,
            );
        }
        Ok(VerifiedRound {
            inputs,
            output,
            logits,
            accepted,
            draft_ms,
            verify_ms,
            draft_attempts,
            draft_confidence,
            confidence_stopped,
            planned_drafts,
            parallel_draft,
            truncated_drafts,
            adaptive_fallback_invalid,
        })
    })();
    if result.is_err() {
        model.abort_verification()?;
    }
    result
}
