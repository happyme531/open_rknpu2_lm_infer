//! Lossless adaptive draft-length and confidence-threshold controller.
//!
//! Adjusts only draft proposal budgets and early-stop thresholds before target
//! verification. Target verification and rejection sampling remain unchanged,
//! so output distributions stay mathematically lossless.

use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveSpecConfig {
    pub enabled: bool,
    pub min_draft: usize,
    pub row_cost_ratio: f64,
    pub p_surv_min: f64,
    pub p_min_low: f64,
    pub p_min_ext: f64,
}

impl Default for AdaptiveSpecConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_draft: 2,
            row_cost_ratio: 0.10,
            p_surv_min: 0.08,
            p_min_low: 0.20,
            p_min_ext: 0.45,
        }
    }
}

/// Per-step MoE expert-paging telemetry shared with `experts::paged` and `model.rs`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MoEStepTelemetry {
    pub window_slots: usize,
    pub total_experts: usize,
    pub top_k: usize,
    pub delta_unique: u64,
    pub delta_cold: u64,
    pub delta_io_ms: f64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RoundObservation {
    pub caller_n_max: usize,
    pub planned_drafts: usize,
    pub verified_drafts: usize,
    pub accepted: usize,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub truncated_drafts: usize,
    pub fallback_invalid: bool,
    pub moe: Option<MoEStepTelemetry>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveLenOptions {
    pub min_draft: usize,
    pub row_cost_ratio: f64,
    pub p_surv_min: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveLenDecision {
    pub k_selected: usize,
    pub k_input: usize,
    pub eal_selected: f64,
    pub utility_selected: f64,
    pub truncated: bool,
    pub fallback_invalid: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveStepPlan {
    pub max_draft: usize,
    /// Caller's static cutoff; applies to all positions (including `<= min_draft`).
    pub p_min: f64,
    /// Adaptive cutoff applied only to positions `> min_draft`.
    pub p_min_adapt: f64,
    /// Stricter adaptive cutoff applied to extension positions `> base_pos`.
    pub p_min_ext: f64,
    pub base_pos: usize,
    pub adaptive_len: AdaptiveLenOptions,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct AdaptiveSpecStats {
    pub enabled: bool,
    pub plans: u64,
    pub expansions: u64,
    pub contractions: u64,
    pub truncations: u64,
    pub fallback_invalid: u64,
    pub high_hit_keeps: u64,
    pub sum_k_planned: u64,
    pub sum_k_input: u64,
    pub sum_k_selected: u64,
}

/// Select the draft prefix length maximizing `EAL(k) / (1 + alpha * k)`
/// subject to `k >= min_draft` and cumulative survival `S_k >= p_surv_min`.
pub fn select_optimal_length(
    probs: &[f64],
    min_draft: usize,
    row_cost_ratio: f64,
    p_surv_min: f64,
) -> AdaptiveLenDecision {
    let k_input = probs.len();
    if k_input == 0 {
        return AdaptiveLenDecision {
            k_selected: 0,
            k_input: 0,
            eal_selected: 1.0,
            utility_selected: 1.0,
            truncated: false,
            fallback_invalid: false,
        };
    }

    let mut surv = Vec::with_capacity(k_input);
    let mut acc = 1.0_f64;
    for &p in probs {
        if !p.is_finite() || !(-1e-4..=1.0 + 1e-4).contains(&p) {
            return AdaptiveLenDecision {
                k_selected: k_input,
                k_input,
                eal_selected: 1.0,
                utility_selected: 1.0,
                truncated: false,
                fallback_invalid: true,
            };
        }
        acc *= p.clamp(0.0, 1.0);
        surv.push(acc);
    }

    let k_min = min_draft.clamp(1, k_input);
    let alpha = if row_cost_ratio.is_finite() {
        row_cost_ratio.clamp(0.0, 2.0)
    } else {
        0.0
    };
    let p_floor = if p_surv_min.is_finite() {
        p_surv_min.clamp(0.0, 1.0)
    } else {
        0.0
    };

    let mut k_elig_max = k_min;
    for k in (k_min + 1)..=k_input {
        if p_floor > 0.0 && surv[k - 1] < p_floor {
            break;
        }
        k_elig_max = k;
    }

    let mut eal_run = 1.0_f64;
    let mut best_k = k_min;
    let mut best_eal = 1.0_f64;
    let mut best_util = f64::NEG_INFINITY;
    let mut have_best = false;

    for k in 1..=k_elig_max {
        eal_run += surv[k - 1];
        if k >= k_min {
            let util = eal_run / (1.0 + alpha * k as f64);
            if !have_best || util > best_util + 1e-9 {
                have_best = true;
                best_k = k;
                best_eal = eal_run;
                best_util = util;
            }
        }
    }

    AdaptiveLenDecision {
        k_selected: best_k,
        k_input,
        eal_selected: best_eal,
        utility_selected: best_util,
        truncated: best_k < k_input,
        fallback_invalid: false,
    }
}

const MAX_POS: usize = 16;
const MIN_WARMUP_STEPS: u64 = 4;
const COOLDOWN_STEPS: usize = 2;

pub struct AdaptiveSpecState {
    config: AdaptiveSpecConfig,
    stats: AdaptiveSpecStats,
    n_cur: Option<usize>,
    acc_ema: f64,
    acc_succ_ema: f64,
    acc_trials_ema: f64,
    p_pos_num: [f64; MAX_POS],
    p_pos_den: [f64; MAX_POS],
    hi_streak: usize,
    lo_streak: usize,
    updates: u64,
    steps_since_change: usize,
    skipped_cold_outlier: bool,
    has_io_sample: bool,
    miss_rate_ema: f64,
    miss1_ema: f64,
    t_miss_ema: f64,
    io_frac_ema: f64,
    t_draft_base_ema: f64,
    t_verify_base_ema: f64,
    obs_draft_ms_ema: [f64; MAX_POS],
    obs_draft_cnt: [u32; MAX_POS],
    obs_verify_comp_ms_ema: [f64; MAX_POS],
    obs_verify_comp_cnt: [u32; MAX_POS],
}

impl AdaptiveSpecState {
    pub fn new(config: AdaptiveSpecConfig) -> Self {
        Self {
            config,
            stats: AdaptiveSpecStats {
                enabled: config.enabled,
                ..Default::default()
            },
            n_cur: None,
            acc_ema: 0.55,
            acc_succ_ema: 0.0,
            acc_trials_ema: 0.0,
            p_pos_num: [0.0; MAX_POS],
            p_pos_den: [0.0; MAX_POS],
            hi_streak: 0,
            lo_streak: 0,
            updates: 0,
            steps_since_change: COOLDOWN_STEPS,
            skipped_cold_outlier: false,
            has_io_sample: false,
            miss_rate_ema: 0.0,
            miss1_ema: 0.0,
            t_miss_ema: 0.0,
            io_frac_ema: 0.0,
            t_draft_base_ema: 0.0,
            t_verify_base_ema: 0.0,
            obs_draft_ms_ema: [0.0; MAX_POS],
            obs_draft_cnt: [0; MAX_POS],
            obs_verify_comp_ms_ema: [0.0; MAX_POS],
            obs_verify_comp_cnt: [0; MAX_POS],
        }
    }

    pub fn enabled(&self) -> bool {
        self.config.enabled
    }

    pub fn stats(&self) -> &AdaptiveSpecStats {
        &self.stats
    }

    pub fn record_invalid_fallback(&mut self) {
        self.stats.fallback_invalid += 1;
    }

    fn bounds(&self, caller_n_max: usize) -> (usize, usize, usize) {
        let lo = self.config.min_draft.clamp(1, caller_n_max);
        let hi = caller_n_max;
        let n_base = if hi >= 6 {
            4.clamp(lo, hi)
        } else {
            (lo + 1).clamp(lo, hi)
        };
        (lo, hi, n_base)
    }

    pub fn plan_step(
        &mut self,
        caller_n_max: usize,
        caller_p_min: f64,
    ) -> Option<AdaptiveStepPlan> {
        // Bypass with zero overhead when disabled or when no contraction,
        // expansion, or intra-step truncation is possible.
        if !self.config.enabled || caller_n_max <= self.config.min_draft.max(1) {
            return None;
        }
        let (lo, hi, n_base) = self.bounds(caller_n_max);
        if self.n_cur.is_none() {
            self.n_cur = Some(n_base);
        }
        let step_n = self.n_cur.unwrap_or(n_base).clamp(lo, hi);
        let p_min_adapt = if step_n <= lo + 1 && self.acc_ema < 0.42 {
            self.config.p_min_low.max(caller_p_min)
        } else {
            caller_p_min
        };
        let p_min_ext = if step_n > n_base && self.config.p_min_ext > 0.0 {
            p_min_adapt.max(self.config.p_min_ext)
        } else {
            0.0
        };
        let alpha_eff = if self.has_io_sample {
            (self.config.row_cost_ratio + 0.35 * self.io_frac_ema).min(1.5)
        } else {
            self.config.row_cost_ratio
        };

        self.stats.plans += 1;
        self.stats.sum_k_planned += step_n as u64;

        Some(AdaptiveStepPlan {
            max_draft: step_n,
            p_min: caller_p_min,
            p_min_adapt,
            p_min_ext,
            base_pos: n_base,
            adaptive_len: AdaptiveLenOptions {
                min_draft: lo,
                row_cost_ratio: alpha_eff,
                p_surv_min: self.config.p_surv_min,
            },
        })
    }

    pub fn observe_round(&mut self, obs: RoundObservation) {
        let RoundObservation {
            caller_n_max,
            planned_drafts,
            verified_drafts,
            accepted,
            draft_ms,
            verify_ms,
            truncated_drafts,
            fallback_invalid,
            moe,
        } = obs;
        if !self.config.enabled || caller_n_max <= self.config.min_draft.max(1) {
            return;
        }
        if fallback_invalid {
            self.record_invalid_fallback();
        }
        let (lo, hi, n_base) = self.bounds(caller_n_max);
        if self.n_cur.is_none() {
            self.n_cur = Some(n_base);
        }
        let a = accepted.min(verified_drafts);
        let nv = verified_drafts;

        self.stats.sum_k_input += (nv + truncated_drafts) as u64;
        self.stats.sum_k_selected += nv as u64;
        if truncated_drafts > 0 {
            self.stats.truncations += 1;
        }

        if nv > 0 {
            let ratio = a as f64 / nv as f64;
            self.acc_ema = 0.65 * self.acc_ema + 0.35 * ratio;

            let trials = (a + 1).min(nv) as f64;
            self.acc_succ_ema = 0.85 * self.acc_succ_ema + a as f64;
            self.acc_trials_ema = 0.85 * self.acc_trials_ema + trials;

            let p_geo = self.predict_p_geo();
            let untested_decay = if p_geo >= 0.72 { 0.75 } else { 0.96 };
            for j in 0..MAX_POS {
                if j < nv {
                    self.p_pos_num[j] *= 0.88;
                    self.p_pos_den[j] *= 0.88;
                    if j < a {
                        self.p_pos_num[j] += 1.0;
                        self.p_pos_den[j] += 1.0;
                    } else if j == a {
                        self.p_pos_den[j] += 1.0;
                    }
                } else {
                    self.p_pos_num[j] *= untested_decay;
                    self.p_pos_den[j] *= untested_decay;
                }
            }
        }

        self.steps_since_change = self.steps_since_change.saturating_add(1);

        let mut anchored_this_step = false;
        if let Some(t) = moe
            && t.delta_unique >= 8
        {
            let draft_ms = if draft_ms.is_finite() && draft_ms > 0.0 {
                draft_ms
            } else {
                0.0
            };
            let verify_ms = if verify_ms.is_finite() && verify_ms > 0.0 {
                verify_ms
            } else {
                0.0
            };
            let step_ms = draft_ms + verify_ms;
            let np = if planned_drafts > 0 {
                planned_drafts
            } else {
                nv
            };
            let m = (nv + 1).max(1) as f64;
            let miss_rate = (t.delta_cold as f64 / t.delta_unique as f64).clamp(0.0, 1.0);
            let io_frac = if step_ms > 0.0 && step_ms.is_finite() {
                (t.delta_io_ms / step_ms).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let scale = m.powf(0.85);
            let m1 = t.delta_cold as f64 / scale;
            let t_miss = if t.delta_cold >= 4 && t.delta_io_ms > 0.1 {
                Some((t.delta_io_ms / t.delta_cold as f64).clamp(0.05, 8.0))
            } else {
                None
            };
            let verify_comp_ms = (verify_ms - t.delta_io_ms).max(0.0);

            if !self.skipped_cold_outlier
                && !self.has_io_sample
                && self.updates == 0
                && miss_rate > 0.35
            {
                self.skipped_cold_outlier = true;
            } else {
                let draft_base_est = draft_ms / (1.0 + 0.1 * np as f64);
                let verify_base_est = verify_comp_ms / (1.0 + 0.1 * m);
                if !self.has_io_sample {
                    self.has_io_sample = true;
                    self.miss_rate_ema = miss_rate;
                    self.miss1_ema = m1;
                    self.io_frac_ema = io_frac;
                    self.t_draft_base_ema = draft_base_est;
                    self.t_verify_base_ema = verify_base_est;
                    if let Some(tm) = t_miss {
                        self.t_miss_ema = tm;
                    }
                } else {
                    let fast_reanchor = self.updates <= 2 && m1 < 0.5 * self.miss1_ema;
                    let alpha = if fast_reanchor { 0.85 } else { 0.25 };
                    self.miss_rate_ema = (1.0 - alpha) * self.miss_rate_ema + alpha * miss_rate;
                    self.miss1_ema = (1.0 - alpha) * self.miss1_ema + alpha * m1;
                    self.io_frac_ema = (1.0 - alpha) * self.io_frac_ema + alpha * io_frac;
                    self.t_draft_base_ema =
                        (1.0 - alpha) * self.t_draft_base_ema + alpha * draft_base_est;
                    self.t_verify_base_ema =
                        (1.0 - alpha) * self.t_verify_base_ema + alpha * verify_base_est;
                    if let Some(tm) = t_miss {
                        self.t_miss_ema = if self.t_miss_ema <= 0.0 {
                            tm
                        } else {
                            (1.0 - alpha) * self.t_miss_ema + alpha * tm
                        };
                    }
                }
                if np < MAX_POS {
                    if self.obs_draft_cnt[np] == 0 {
                        self.obs_draft_ms_ema[np] = draft_ms;
                    } else {
                        self.obs_draft_ms_ema[np] =
                            0.75 * self.obs_draft_ms_ema[np] + 0.25 * draft_ms;
                    }
                    self.obs_draft_cnt[np] = self.obs_draft_cnt[np].saturating_add(1);
                }
                if nv < MAX_POS {
                    if self.obs_verify_comp_cnt[nv] == 0 {
                        self.obs_verify_comp_ms_ema[nv] = verify_comp_ms;
                    } else {
                        self.obs_verify_comp_ms_ema[nv] =
                            0.75 * self.obs_verify_comp_ms_ema[nv] + 0.25 * verify_comp_ms;
                    }
                    self.obs_verify_comp_cnt[nv] = self.obs_verify_comp_cnt[nv].saturating_add(1);
                }
                anchored_this_step = true;
            }
        }
        if anchored_this_step || moe.is_none() {
            self.updates = self.updates.saturating_add(1);
        }

        let is_high_hit_resident =
            !self.has_io_sample || ((1.0 - self.miss_rate_ema) >= 0.90 && self.io_frac_ema <= 0.20);

        if is_high_hit_resident {
            if self.has_io_sample {
                self.stats.high_hit_keeps += 1;
            }
            self.update_resident(lo, hi, n_base, nv, a);
        } else {
            self.update_streaming(lo, hi);
        }
    }

    fn update_resident(&mut self, lo: usize, hi: usize, n_base: usize, nv: usize, a: usize) {
        if nv == 0 {
            return;
        }
        let cur = self.n_cur.unwrap_or(n_base).clamp(lo, hi);
        let high_hit = (a == nv) || (nv >= 4 && a >= nv - 1);
        let low_hit = (a == 0) || (nv >= 3 && a <= 1);
        let mut next = cur;

        if high_hit {
            self.hi_streak += 1;
            self.lo_streak = 0;
            if self.hi_streak >= 2 || (a == nv && (nv >= 3 || self.acc_ema >= 0.72)) {
                next = (cur + 1).min(hi);
                self.hi_streak = 0;
            }
        } else if low_hit {
            self.lo_streak += 1;
            self.hi_streak = 0;
            if (self.lo_streak >= 2 && self.acc_ema < 0.52) || (a == 0 && self.acc_ema <= 0.38) {
                next = cur.saturating_sub(1).max(lo);
                self.lo_streak = 0;
            }
        } else {
            self.hi_streak = 0;
            self.lo_streak = 0;
            if cur < n_base && self.acc_ema >= 0.60 {
                next = (cur + 1).min(hi);
            }
        }

        self.apply_n_cur(cur, next);
    }

    fn update_streaming(&mut self, lo: usize, hi: usize) {
        if self.updates < MIN_WARMUP_STEPS {
            return;
        }
        let cur = self.n_cur.unwrap_or(lo).clamp(lo, hi);
        let tps_cur = self.predict_tps(cur);
        if tps_cur <= 0.0 || !tps_cur.is_finite() {
            return;
        }
        let mut k_best = cur;
        let mut tps_best = tps_cur;
        for k in lo..=hi {
            let tps = self.predict_tps(k);
            if tps > tps_best {
                tps_best = tps;
                k_best = k;
            }
        }
        if k_best == cur {
            return;
        }
        let rel_gain = (tps_best - tps_cur) / tps_cur;
        let req_hyst = if k_best > cur { 0.02 } else { 0.04 };
        if rel_gain < req_hyst {
            return;
        }
        let mut urgent_jump = rel_gain >= 0.15;
        if k_best < cur && self.updates < 6 {
            urgent_jump = false;
        }
        if !urgent_jump && self.steps_since_change < COOLDOWN_STEPS {
            return;
        }
        let next = if urgent_jump {
            k_best.clamp(lo, hi)
        } else if k_best > cur {
            (cur + 1).min(hi)
        } else {
            cur.saturating_sub(1).max(lo)
        };
        self.apply_n_cur(cur, next);
    }

    fn apply_n_cur(&mut self, cur: usize, next: usize) {
        self.n_cur = Some(next);
        if next > cur {
            self.stats.expansions += 1;
            self.steps_since_change = 0;
        } else if next < cur {
            self.stats.contractions += 1;
            self.steps_since_change = 0;
        }
    }

    fn predict_p_geo(&self) -> f64 {
        if self.acc_trials_ema > 0.0 {
            (self.acc_succ_ema / self.acc_trials_ema).clamp(0.05, 0.99)
        } else {
            self.acc_ema.clamp(0.05, 0.99)
        }
    }

    fn predict_eal(&self, k: usize) -> f64 {
        let p_geo = self.predict_p_geo();
        let mut surv = 1.0_f64;
        let mut eal = 1.0_f64;
        for j in 0..k {
            let p_j = if j < MAX_POS && self.p_pos_den[j] >= 1.5 {
                (self.p_pos_num[j] / self.p_pos_den[j]).clamp(0.02, 0.995)
            } else {
                p_geo
            };
            surv *= p_j;
            eal += surv;
        }
        eal
    }

    fn predict_step_ms(&self, k: usize) -> f64 {
        let m = (k + 1) as f64;
        let draft_ms = if k < MAX_POS && self.obs_draft_cnt[k] > 0 {
            self.obs_draft_ms_ema[k]
        } else {
            self.t_draft_base_ema * (1.0 + 0.1 * k as f64)
        };
        let verify_comp_ms = if k < MAX_POS && self.obs_verify_comp_cnt[k] > 0 {
            self.obs_verify_comp_ms_ema[k]
        } else {
            self.t_verify_base_ema * (1.0 + 0.1 * m)
        };
        let est_cold = (self.miss1_ema * m.powf(0.85)).max(0.0);
        let io_ms = (est_cold * self.t_miss_ema).max(0.0);
        (draft_ms + verify_comp_ms + io_ms).max(1e-3)
    }

    fn predict_tps(&self, k: usize) -> f64 {
        self.predict_eal(k) / self.predict_step_ms(k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_optimal_length_empty() {
        let d = select_optimal_length(&[], 2, 0.10, 0.08);
        assert_eq!(d.k_selected, 0);
        assert_eq!(d.k_input, 0);
        assert!(!d.truncated);
        assert!(!d.fallback_invalid);
        assert!((d.eal_selected - 1.0).abs() < 1e-12);
    }

    #[test]
    fn select_optimal_length_invalid_fallback() {
        let d1 = select_optimal_length(&[0.8, f64::NAN, 0.7], 1, 0.1, 0.08);
        assert!(d1.fallback_invalid);
        assert!(!d1.truncated);
        assert_eq!(d1.k_selected, 3);
        assert_eq!(d1.k_input, 3);

        let d2 = select_optimal_length(&[0.8, 1.2], 1, 0.1, 0.08);
        assert!(d2.fallback_invalid);
        assert_eq!(d2.k_selected, 2);

        let d3 = select_optimal_length(&[-0.1, 0.5], 1, 0.1, 0.08);
        assert!(d3.fallback_invalid);
        assert_eq!(d3.k_selected, 2);
    }

    #[test]
    fn select_optimal_length_unimodal_exact_optimum() {
        // surv: [0.9, 0.81, 0.081, 0.0081]
        // eal:  [1.9, 2.71, 2.791, 2.7991]
        // with alpha = 0.2:
        // k=1: 1.9 / 1.2 = 1.5833
        // k=2: 2.71 / 1.4 = 1.9357  <-- optimum
        // k=3: 2.791 / 1.6 = 1.7444
        // k=4: 2.7991 / 1.8 = 1.5551
        let d = select_optimal_length(&[0.9, 0.9, 0.1, 0.1], 1, 0.2, 0.0);
        assert_eq!(d.k_selected, 2);
        assert!(d.truncated);
        assert!(!d.fallback_invalid);
        assert!((d.eal_selected - 2.71).abs() < 1e-9);
    }

    #[test]
    fn select_optimal_length_p_surv_min_truncation() {
        // surv: [0.5, 0.25, 0.05, 0.025] -> with p_surv_min = 0.08, k=3 is ineligible.
        let d = select_optimal_length(&[0.5, 0.5, 0.2, 0.5], 1, 0.0, 0.08);
        assert_eq!(d.k_selected, 2);
        assert!(d.truncated);
    }

    #[test]
    fn select_optimal_length_respects_min_draft() {
        let d = select_optimal_length(&[0.1, 0.1, 0.1, 0.1], 3, 0.5, 0.2);
        assert_eq!(d.k_selected, 3);
        assert!(d.truncated);
    }

    fn obs(
        caller_n_max: usize,
        verified_drafts: usize,
        accepted: usize,
        step_ms: f64,
        moe: Option<MoEStepTelemetry>,
    ) -> RoundObservation {
        RoundObservation {
            caller_n_max,
            planned_drafts: verified_drafts,
            verified_drafts,
            accepted,
            draft_ms: 0.0,
            verify_ms: step_ms,
            truncated_drafts: 0,
            fallback_invalid: false,
            moe,
        }
    }

    #[test]
    fn resident_expands_on_high_acceptance_and_activates_p_min_ext() {
        let cfg = AdaptiveSpecConfig {
            enabled: true,
            min_draft: 2,
            row_cost_ratio: 0.10,
            p_surv_min: 0.08,
            p_min_low: 0.20,
            p_min_ext: 0.45,
        };
        let mut state = AdaptiveSpecState::new(cfg);
        let caller_n_max = 7; // n_base = 4
        let plan0 = state.plan_step(caller_n_max, 0.10).unwrap();
        assert_eq!(plan0.max_draft, 4);
        assert_eq!(plan0.base_pos, 4);
        assert_eq!(plan0.p_min_ext, 0.0);

        // Perfect acceptance expands immediately when a == nv && nv >= 3.
        state.observe_round(obs(caller_n_max, 4, 4, 10.0, None));
        let plan1 = state.plan_step(caller_n_max, 0.10).unwrap();
        assert_eq!(plan1.max_draft, 5);
        assert!(plan1.p_min_ext >= 0.45);
        assert_eq!(state.stats().expansions, 1);
    }

    #[test]
    fn bypasses_when_window_does_not_exceed_min_draft() {
        let mut state = AdaptiveSpecState::new(AdaptiveSpecConfig::default());
        assert!(state.plan_step(0, 0.0).is_none());
        assert!(state.plan_step(1, 0.0).is_none());
        assert!(state.plan_step(2, 0.0).is_none());
        assert_eq!(state.stats().plans, 0);

        let mut min1 = AdaptiveSpecState::new(AdaptiveSpecConfig {
            min_draft: 1,
            ..Default::default()
        });
        assert!(min1.plan_step(1, 0.0).is_none());
        assert!(min1.plan_step(2, 0.0).is_some());
    }

    #[test]
    fn streaming_separates_draft_and_verify_costs_on_truncation() {
        let mut state = AdaptiveSpecState::new(AdaptiveSpecConfig::default());
        let moe = MoEStepTelemetry {
            window_slots: 16,
            total_experts: 64,
            top_k: 4,
            delta_unique: 40,
            delta_cold: 10,
            delta_io_ms: 10.0,
        };
        // Planned 7 drafts (70 ms draft cost), truncated to 2 verified drafts (20 ms verify cost).
        state.observe_round(RoundObservation {
            caller_n_max: 7,
            planned_drafts: 7,
            verified_drafts: 2,
            accepted: 1,
            draft_ms: 70.0,
            verify_ms: 20.0,
            truncated_drafts: 5,
            fallback_invalid: false,
            moe: Some(moe),
        });
        assert_eq!(state.obs_draft_cnt[7], 1);
        assert_eq!(state.obs_draft_cnt[2], 0);
        assert_eq!(state.obs_verify_comp_cnt[2], 1);
        assert!((state.obs_draft_ms_ema[7] - 70.0).abs() < 1e-9);
        assert!((state.obs_verify_comp_ms_ema[2] - 10.0).abs() < 1e-9);
        assert!(
            state.predict_step_ms(2) < state.predict_step_ms(7),
            "short window cost ({}) should stay below long window cost ({})",
            state.predict_step_ms(2),
            state.predict_step_ms(7)
        );
    }

    #[test]
    fn resident_debounces_single_miss_and_contracts_on_low_acceptance() {
        let cfg = AdaptiveSpecConfig {
            enabled: true,
            min_draft: 2,
            ..Default::default()
        };
        let mut state = AdaptiveSpecState::new(cfg);
        let caller_n_max = 7; // n_base = 4
        let _ = state.plan_step(caller_n_max, 0.10).unwrap();

        // Single miss with high initial acc_ema should NOT contract.
        state.observe_round(obs(caller_n_max, 4, 1, 10.0, None));
        assert_eq!(state.plan_step(caller_n_max, 0.10).unwrap().max_draft, 4);
        assert_eq!(state.stats().contractions, 0);

        // Sustained low acceptance contracts down and enables p_min_low when step_n <= lo + 1.
        state.observe_round(obs(caller_n_max, 4, 0, 10.0, None));
        assert_eq!(state.plan_step(caller_n_max, 0.10).unwrap().max_draft, 3);
        let plan_low = state.plan_step(caller_n_max, 0.10).unwrap();
        assert_eq!(plan_low.p_min, 0.10);
        assert_eq!(plan_low.p_min_adapt, 0.20);
        assert!(state.stats().contractions >= 1);
    }

    #[test]
    fn streaming_skips_cold_step0_outlier_and_contracts_under_heavy_io() {
        let cfg = AdaptiveSpecConfig {
            enabled: true,
            min_draft: 2,
            ..Default::default()
        };
        let mut state = AdaptiveSpecState::new(cfg);
        let caller_n_max = 7; // n_base = 4
        let _ = state.plan_step(caller_n_max, 0.05).unwrap();

        // Cold step-0 outlier should be skipped without anchoring IO state.
        let cold_outlier = MoEStepTelemetry {
            window_slots: 16,
            total_experts: 64,
            top_k: 4,
            delta_unique: 40,
            delta_cold: 32,
            delta_io_ms: 80.0,
        };
        state.observe_round(obs(caller_n_max, 4, 2, 100.0, Some(cold_outlier)));
        assert!(!state.has_io_sample);
        assert_eq!(state.updates, 0);

        // Sustained heavy IO miss rate with moderate acceptance contracts draft window.
        let heavy_io = MoEStepTelemetry {
            window_slots: 16,
            total_experts: 64,
            top_k: 4,
            delta_unique: 40,
            delta_cold: 24,
            delta_io_ms: 60.0,
        };
        for _ in 0..8 {
            state.observe_round(obs(caller_n_max, 4, 1, 75.0, Some(heavy_io)));
        }
        assert!(state.has_io_sample);
        let plan = state.plan_step(caller_n_max, 0.05).unwrap();
        assert!(
            plan.max_draft < 4,
            "expected contraction, got {}",
            plan.max_draft
        );
        assert!(state.stats().contractions >= 1);
    }

    #[test]
    fn streaming_high_hit_bypasses_to_resident_and_counts_keeps() {
        let cfg = AdaptiveSpecConfig {
            enabled: true,
            min_draft: 2,
            ..Default::default()
        };
        let mut state = AdaptiveSpecState::new(cfg);
        let caller_n_max = 7;
        let _ = state.plan_step(caller_n_max, 0.05).unwrap();

        let high_hit = MoEStepTelemetry {
            window_slots: 64,
            total_experts: 64,
            top_k: 4,
            delta_unique: 40,
            delta_cold: 1, // 97.5% hit rate
            delta_io_ms: 1.0,
        };
        for _ in 0..3 {
            state.observe_round(obs(caller_n_max, 4, 4, 20.0, Some(high_hit)));
        }
        assert!(state.stats().high_hit_keeps >= 3);
        assert_eq!(state.stats().expansions, 3);
        assert_eq!(state.plan_step(caller_n_max, 0.05).unwrap().max_draft, 7);
    }
}
